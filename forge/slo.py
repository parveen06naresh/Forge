"""SLO controller: keeps per-token latency under a promised limit, and says when it can't.

The promise is two limits per request: time to first token (TTFT) and time per output
token (TPOT). Every engine step is one inter-token gap for every decoding request in it,
so holding p99 *step* latency under the TPOT limit holds p99 per-token latency.

How (Pacer's method, github.com/parveen06naresh/pacer-serve):

1. A learned step-latency model. Seven physical features of a step (dense tokens,
   prefill attention work, decode KV reads, padding, sequence counts) with non-negative
   coefficients, fit at startup by timing random step shapes on this machine.
2. Online conformal calibration (adaptive conformal inference, Gibbs & Candes 2021, in
   C++). After every step it updates a bound q on actual/predicted latency so that the
   long-run fraction of steps above q * prediction converges to alpha (default 1%), even
   when the hardware drifts (noisy neighbours, throttling).
3. Two batching knobs, set every step from target = TPOT limit / q:
     prefill budget  the largest chunk of prompt tokens whose predicted step fits the target
     admission       a new request joins the batch only if the decode step it creates fits
   Prompts are ordered by Moore-Hodgson, the exact minimiser of TTFT deadline misses.

Honest reporting: `status()` compares what users actually saw (recent p99 inter-token
latency and TTFT) with the limits, and reports "violated" with the reason (load, or a
machine too slow for the limit even at batch size 1) instead of hiding it.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

import numpy as np

from ._ext import core

log = logging.getLogger("forge.slo")


def featurize(prefill: list[tuple[int, int]], decode: list[int]) -> np.ndarray:
    """prefill: (chunk_len, ctx_after) per prompt chunk; decode: ctx_after per decode token."""
    n_dec = len(decode)
    return np.array([
        1.0,
        float(sum(n for n, _ in prefill) + n_dec),
        float(sum(n * L for n, L in prefill)),
        float(sum(decode)),
        float(n_dec * max(decode)) if decode else 0.0,
        float(len(prefill)),
        float(n_dec),
    ])


@dataclass
class LatencyModel:
    coef: np.ndarray

    def predict(self, prefill: list[tuple[int, int]], decode: list[int]) -> float:
        return float(featurize(prefill, decode) @ self.coef)

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray) -> LatencyModel:
        """Non-negative least squares on *relative* error (every coefficient has a unit)."""
        from scipy.optimize import nnls

        w = 1.0 / y
        coef, _ = nnls(X * w[:, None], y * w)
        return cls(coef)


def profile(executor, n_shapes: int, max_tokens: int, max_ctx: int, max_seqs: int, seed: int = 0):
    """Time random step shapes on the real executor; returns (features, seconds).

    Uses scratch requests in the real KV cache (it must be empty: this runs at startup).
    """
    from .request import Request, SamplingParams

    rng = np.random.default_rng(seed)
    vocab = executor.model.cfg.vocab_size
    cache = executor.cache
    X, y = [], []
    for k in range(n_shapes + 2):  # the first two warm up allocators and thread pools
        kind = rng.choice(["decode", "prefill", "mixed"], p=[0.35, 0.25, 0.4])
        batch = []
        if kind in ("decode", "mixed"):
            for _ in range(int(rng.integers(1, max_seqs + 1))):
                ctx = int(rng.integers(8, max_ctx))
                r = Request(-1, [0] * (ctx - 1), SamplingParams(max_tokens=2))
                r.num_prefilled = ctx - 1
                r.output_ids = [int(rng.integers(0, vocab))]
                batch.append((r, 1))
        if kind in ("prefill", "mixed"):
            n = min(int(np.exp(rng.uniform(0, np.log(max(2, max_tokens - len(batch)))))), max_ctx - 1)
            done = int(rng.integers(0, max(1, max_ctx - n)))
            r = Request(-1, rng.integers(0, vocab, done + n).tolist(), SamplingParams(max_tokens=1))
            r.num_prefilled = done
            batch.append((r, n))
        need = sum(cache.blocks_needed(r.footprint) for r, _ in batch)
        if need > cache.num_free:
            continue
        for r, _ in batch:
            r.blocks = cache.allocate(r.footprint)
        pre = [(n, r.num_prefilled + n) for r, n in batch if r.in_prefill]
        dec = [r.context_len + 1 for r, n in batch if not r.in_prefill]
        dt, _ = executor.run(batch)
        for r, _ in batch:
            cache.free(r.blocks)
        if k >= 2:
            X.append(featurize(pre, dec))
            y.append(dt)
    return np.array(X), np.array(y)


class SLOController:
    def __init__(self, model: LatencyModel, tpot_limit: float, ttft_limit: float, enabled: bool = True,
                 alpha: float = 0.01, gamma: float = 0.005, window: int = 512, warmup: int = 32):
        self.lat = model
        self.tpot_limit = tpot_limit
        self.ttft_limit = ttft_limit
        self.enabled = enabled
        self.alpha = alpha
        self.aci = core.OnlineConformal(alpha, gamma, window, warmup)
        self.planner = core.BudgetPlanner([float(c) for c in model.coef])
        self.step_lat: deque[float] = deque(maxlen=window)        # steps that had decodes
        self.ttfts: deque[float] = deque(maxlen=200)
        self.met: deque[bool] = deque(maxlen=200)
        self.state = "holding"
        self.reason = ""
        self.queued = 0

    # --------------------------------------------------------------- calibration
    def bound(self) -> float:
        """Upper (1 - alpha) bound on actual / predicted step latency (1.0 until warmed up)."""
        return self.aci.bound() if self.aci.ready else 1.0

    def target(self) -> float:
        """Longest a step may take, as predicted by the latency model, to hold the TPOT limit."""
        return self.tpot_limit / max(self.bound(), 1e-6)

    def observe(self, prefill: list[tuple[int, int]], decode: list[int], seconds: float) -> None:
        self.aci.update(seconds / max(self.lat.predict(prefill, decode), 1e-6))
        if decode:
            self.step_lat.append(seconds)

    # --------------------------------------------------------------- decisions
    def prefill_budget(self, remaining: list[int], prefilled: list[int], decode_ctx: list[int], hi: int) -> int:
        """Largest number of prompt tokens (packed in order) whose predicted step fits the target."""
        target = self.target() if decode_ctx else float("inf")
        return self.planner.plan(remaining, prefilled, decode_ctx, target, hi)

    def can_admit(self, decode_ctx: list[int]) -> bool:
        """Would a pure decode step over these contexts still fit the target?"""
        return self.lat.predict([], decode_ctx) <= self.target()

    def order(self, now: float, reqs: list) -> list:
        """Moore-Hodgson order of prompts: fewest TTFT-limit misses, then the late ones."""
        if len(reqs) < 2:
            return list(reqs)
        c = self.lat.coef
        scale = self.aci.center() if self.aci.ready else 1.0
        cost = [scale * (c[1] * r.remaining_prefill + c[2] * r.remaining_prefill * r.prompt_len + c[5]) for r in reqs]
        idx = core.moore_hodgson([r.arrival for r in reqs], cost, [r.rid for r in reqs], now, self.ttft_limit)
        return [reqs[i] for i in idx]

    # --------------------------------------------------------------- reporting
    def record_request(self, ttft: float | None, tpot: float | None) -> bool:
        ok = ttft is not None and ttft <= self.ttft_limit and (tpot is None or tpot <= self.tpot_limit)
        if ttft is not None:
            self.ttfts.append(ttft)
        self.met.append(ok)
        return ok

    def update_state(self, queued: int) -> None:
        self.queued = queued
        p99_itl = float(np.quantile(self.step_lat, 0.99)) if len(self.step_lat) >= 20 else None
        p99_ttft = float(np.quantile(self.ttfts, 0.99)) if len(self.ttfts) >= 10 else None
        problems = []
        if p99_itl is not None and p99_itl > self.tpot_limit:
            problems.append(f"p99 per-token latency {p99_itl * 1e3:.0f} ms > limit {self.tpot_limit * 1e3:.0f} ms")
        if p99_ttft is not None and p99_ttft > self.ttft_limit:
            problems.append(f"p99 TTFT {p99_ttft:.2f} s > limit {self.ttft_limit:.2f} s")
        if not problems:
            state, reason = "holding", ""
        else:
            batch1 = self.lat.predict([], [64]) * self.bound()
            if batch1 > self.tpot_limit:
                cause = (f"this machine cannot meet the TPOT limit even at batch size 1 "
                         f"(predicted {batch1 * 1e3:.0f} ms per token)")
            elif not self.enabled:
                cause = "SLO controller is off"
            else:
                cause = f"overloaded: {queued} requests waiting for capacity"
            state, reason = "violated", "; ".join(problems) + f" ({cause})"
        if state != self.state:
            (log.warning if state == "violated" else log.info)("SLO %s%s", state, f": {reason}" if reason else "")
        self.state, self.reason = state, reason

    def status(self) -> dict:
        p = lambda xs, q: round(float(np.quantile(xs, q)), 4) if len(xs) else None  # noqa: E731
        return {
            "controller": "on" if self.enabled else "off",
            "state": self.state,
            "reason": self.reason,
            "tpot_limit_s": self.tpot_limit,
            "ttft_limit_s": self.ttft_limit,
            "p50_token_latency_s": p(self.step_lat, 0.5),
            "p99_token_latency_s": p(self.step_lat, 0.99),
            "p99_ttft_s": p(self.ttfts, 0.99),
            "requests_within_slo": round(sum(self.met) / len(self.met), 4) if self.met else None,
            "window_requests": len(self.met),
            "latency_bound": round(self.bound(), 4),
            "bound_misses": int(self.aci.misses),
            "bound_checks": int(self.aci.n),
            "waiting": self.queued,
        }
