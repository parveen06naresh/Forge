"""Live serving metrics per model: latency percentiles, throughput, cost per 1M tokens.

Exposed in Prometheus text format at GET /metrics; every finished request is also logged
as one JSON line on the "forge.requests" logger.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque

import numpy as np

req_log = logging.getLogger("forge.requests")


class Metrics:
    def __init__(self, model: str, usd_per_hour: float, window: int = 2048):
        self.model = model
        self.usd_per_hour = usd_per_hour
        self.lock = threading.Lock()
        self.started = time.time()
        self.requests = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.steps = 0
        self.step_tokens = 0
        self.busy_s = 0.0
        self.finish = {}
        self.ttft = deque(maxlen=window)
        self.tpot = deque(maxlen=window)
        self.e2e = deque(maxlen=window)

    def on_step(self, seconds: float, tokens: int) -> None:
        with self.lock:
            self.steps += 1
            self.step_tokens += tokens
            self.busy_s += seconds

    def on_finish(self, r, slo_met: bool | None) -> None:
        ttft, tpot = r.ttft(), r.tpot()
        e2e = (r.finish_time or time.perf_counter()) - r.arrival
        with self.lock:
            self.requests += 1
            self.prompt_tokens += r.prompt_len
            self.completion_tokens += len(r.output_ids)
            self.finish[r.finish_reason] = self.finish.get(r.finish_reason, 0) + 1
            if ttft is not None:
                self.ttft.append(ttft)
            if tpot is not None:
                self.tpot.append(tpot)
            self.e2e.append(e2e)
        req_log.info(json.dumps({
            "model": self.model, "rid": r.rid, "prompt_tokens": r.prompt_len, "completion_tokens": len(r.output_ids),
            "finish_reason": r.finish_reason, "ttft_s": _r(ttft), "tpot_s": _r(tpot), "e2e_s": _r(e2e),
            "slo_met": slo_met}))

    def cost_per_1m_tokens(self) -> float | None:
        """Compute cost of the engine's busy time per 1M generated tokens, at the configured $/hour."""
        if not self.completion_tokens:
            return None
        return self.usd_per_hour * self.busy_s / 3600 / self.completion_tokens * 1e6

    def snapshot(self) -> dict:
        with self.lock:
            q = lambda xs, p: float(np.quantile(xs, p)) if xs else None  # noqa: E731
            up = time.time() - self.started
            return {
                "requests": self.requests, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "steps": self.steps, "busy_seconds": self.busy_s,
                "uptime_seconds": up, "finish_reasons": dict(self.finish),
                "ttft_p50": q(self.ttft, 0.5), "ttft_p99": q(self.ttft, 0.99),
                "tpot_p50": q(self.tpot, 0.5), "tpot_p99": q(self.tpot, 0.99),
                "e2e_p50": q(self.e2e, 0.5), "e2e_p99": q(self.e2e, 0.99),
                "tokens_per_busy_second": self.step_tokens / self.busy_s if self.busy_s else None,
                "usd_per_hour": self.usd_per_hour, "usd_per_1m_completion_tokens": self.cost_per_1m_tokens(),
            }


def _r(x):
    return None if x is None else round(x, 5)


def prometheus(snapshots: dict[str, dict], slo: dict[str, dict]) -> str:
    lines = []
    gauges = ["requests", "prompt_tokens", "completion_tokens", "steps", "busy_seconds", "ttft_p50", "ttft_p99",
              "tpot_p50", "tpot_p99", "e2e_p50", "e2e_p99", "tokens_per_busy_second", "usd_per_1m_completion_tokens",
              "kv_cache_utilization"]
    for g in gauges:
        lines.append(f"# TYPE forge_{g} gauge")
        for model, s in snapshots.items():
            if s.get(g) is not None:
                lines.append(f'forge_{g}{{model="{model}"}} {s[g]:.6g}')
    lines.append("# TYPE forge_slo_holding gauge")
    for model, s in slo.items():
        lines.append(f'forge_slo_holding{{model="{model}",controller="{s["controller"]}"}} {int(s["state"] == "holding")}')
    lines.append("# TYPE forge_slo_requests_within gauge")
    for model, s in slo.items():
        if s["requests_within_slo"] is not None:
            lines.append(f'forge_slo_requests_within{{model="{model}"}} {s["requests_within_slo"]}')
    return "\n".join(lines) + "\n"
