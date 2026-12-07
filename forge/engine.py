"""Engine: one model's serving loop (scheduler -> executor -> SLO controller), on its own thread.

The API server talks to an engine through two thread-safe calls, `submit` and `abort`;
new tokens come back through each request's `on_token` callback.
"""
from __future__ import annotations

import logging
import threading
import time
import traceback

import torch

from .executor import Executor
from .kv_cache import PagedKVCache
from .metrics import Metrics
from .model import ModelLoadError, PagedLM
from .request import Request, SamplingParams
from .scheduler import Scheduler
from .slo import LatencyModel, SLOController, profile

log = logging.getLogger("forge.engine")


def load_tokenizer(path: str):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(path)
    except Exception as e:  # noqa: BLE001
        raise ModelLoadError(f"cannot load the tokenizer for {path!r}: {e}") from e


def eos_ids(path: str, tokenizer) -> tuple[int, ...]:
    from transformers import GenerationConfig

    ids = set()
    try:
        e = GenerationConfig.from_pretrained(path).eos_token_id
        ids.update(e if isinstance(e, list) else [e] if e is not None else [])
    except OSError:
        pass  # no generation_config.json: the tokenizer's EOS is the only stop token
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return tuple(sorted(ids))


class Engine:
    def __init__(self, name: str, model: PagedLM, tokenizer, stop_ids: tuple[int, ...], cache: PagedKVCache,
                 scheduler: Scheduler, slo: SLOController, metrics: Metrics, seed: int = 0):
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.stop_ids = stop_ids
        self.cache = cache
        self.executor = Executor(model, cache, seed)
        self.scheduler = scheduler
        self.slo = slo
        self.metrics = metrics
        self.max_len = model.cfg.max_len
        self._cv = threading.Condition()
        self._inbox: list[Request] = []
        self._aborts: list[Request] = []
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self._next_rid = 0

    @classmethod
    def build(cls, name: str, path: str, *, dtype: torch.dtype = torch.float32, device: str = "cpu",
              kv_cache_tokens: int = 32768, block_size: int = 16, max_num_seqs: int = 64,
              max_step_tokens: int = 512, tpot_limit: float = 0.25, ttft_limit: float = 5.0,
              slo_controller: bool = True, profile_steps: int = 48, usd_per_hour: float = 0.179,
              max_model_len: int | None = None, compile: bool = True, seed: int = 0) -> Engine:
        tok = load_tokenizer(path)
        model = PagedLM.from_pretrained(path, device=device, dtype=dtype, max_len=max_model_len)
        if compile:  # before profiling, so the latency model fits the program that will serve
            from .compiler import compile_model

            compiled = compile_model(model)
            model.forward, r = compiled.forward, compiled.report
            log.info("%s: compiled (%s backend) in %.2fs: %d -> %d operators, %d generated kernels", name,
                     r.backend, r.compile_seconds, sum(r.ops_before.values()) - r.ops_before.get("param", 0),
                     sum(r.ops_after.values()) - r.ops_after.get("param", 0) - r.ops_after.get("slice_cols", 0),
                     len(r.kernels))
        cache = PagedKVCache.for_budget(model.cfg, kv_cache_tokens, block_size, dtype, device)
        ex = Executor(model, cache, seed)
        t0 = time.perf_counter()
        X, y = profile(ex, profile_steps, max_tokens=min(max_step_tokens, 512),
                       max_ctx=max(16, min(model.cfg.max_len, 1024, cache.capacity_tokens // 4)),
                       max_seqs=min(max_num_seqs, 64), seed=seed)
        lat = LatencyModel.fit(X, y)
        err = float((abs(X @ lat.coef - y) / y).mean())
        log.info("%s: latency model fit on %d timed steps in %.1fs (mean error %.1f%%)", name, len(y),
                 time.perf_counter() - t0, 100 * err)
        slo = SLOController(lat, tpot_limit, ttft_limit, enabled=slo_controller)
        sched = Scheduler(cache, slo, max_num_seqs, max_step_tokens)
        return cls(name, model, tok, eos_ids(path, tok), cache, sched, slo, Metrics(name, usd_per_hour), seed)

    # ------------------------------------------------------------------ API (any thread)
    def start(self) -> Engine:
        """Run this engine on a background thread of its own (tests, embedding). The CLI
        instead runs all engines on the main thread with `EngineLoop`."""
        self._loop = EngineLoop([self])
        self._thread = threading.Thread(target=self._loop.run, name=f"forge-engine-{self.name}", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._loop.stop()
        self._thread.join(timeout=10)

    def submit(self, prompt_ids: list[int], params: SamplingParams, on_token) -> Request:
        """Queue a request. Raises ValueError if it can never fit this engine."""
        if not prompt_ids:
            raise ValueError("the prompt is empty")
        if params.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        total = len(prompt_ids) + params.max_tokens
        if total > self.max_len:
            raise ValueError(f"prompt ({len(prompt_ids)} tokens) + max_tokens ({params.max_tokens}) = {total} "
                             f"exceeds the model's context length {self.max_len}")
        if self.cache.blocks_needed(total) > self.cache.num_blocks:
            raise ValueError(f"request needs {total} KV slots; the cache holds {self.cache.capacity_tokens}")
        if not params.ignore_eos:
            params.stop_token_ids = tuple(sorted(set(params.stop_token_ids) | set(self.stop_ids)))
        with self._cv:
            r = Request(self._next_rid, list(prompt_ids), params, on_token=on_token)
            self._next_rid += 1
            self._inbox.append(r)
            self._cv.notify()
        return r

    def abort(self, r: Request) -> None:
        with self._cv:
            self._aborts.append(r)
            self._cv.notify()

    # ------------------------------------------------------------------ engine thread
    def _finish(self, r: Request, reason: str) -> None:
        r.finish_reason = reason
        r.finish_time = time.perf_counter()
        if r in self.running:
            self.running.remove(r)
            self.cache.free(r.blocks)
            r.blocks = []
        elif r in self.waiting:
            self.waiting.remove(r)
        met = self.slo.record_request(r.ttft(), r.tpot())
        self.metrics.on_finish(r, met)

    def has_work(self) -> bool:
        return bool(self._inbox or self._aborts or self.waiting or self.running)

    def poll(self) -> None:
        """Move new requests in and apply aborts (engine thread)."""
        with self._cv:
            self.waiting.extend(self._inbox)
            self._inbox.clear()
            aborts, self._aborts = self._aborts, []
        for r in aborts:
            if not r.finished:
                self._finish(r, "abort")

    def step(self) -> bool:
        """One scheduling + execution step. Returns False if there was nothing to run."""
        try:
            return self._step()
        except Exception:  # noqa: BLE001 - one bad step must not take the server down
            log.error("engine %s step failed; failing in-flight requests:\n%s", self.name, traceback.format_exc())
            for r in list(self.running) + list(self.waiting):
                self._finish(r, "error")
                if r.on_token is not None:
                    r.on_token(None, "error")
            return True

    def _step(self) -> bool:
        if not (self.waiting or self.running):
            return False
        t0 = time.perf_counter()
        batch = self.scheduler.schedule(t0, self.waiting, self.running)
        if not batch:
            return False
        pre = [(n, r.num_prefilled + n) for r, n in batch if r.in_prefill]
        dec = [r.context_len + 1 for r, n in batch if not r.in_prefill]
        overhead = time.perf_counter() - t0
        dt, produced = self.executor.run(batch)
        self.slo.observe(pre, dec, dt + overhead)  # users feel scheduling time too
        self.metrics.on_step(dt + overhead, sum(n for _, n in batch))
        for r, tok in produced:
            reason = None
            if tok in r.params.stop_token_ids:
                reason = "stop"
            elif len(r.output_ids) >= r.params.max_tokens:
                reason = "length"
            if reason:
                self._finish(r, reason)
            if r.on_token is not None:
                r.on_token(tok, reason)
        if self.metrics.steps % 8 == 0:
            self.slo.update_state(len(self.waiting))
        return True


class EngineLoop:
    """Steps every engine on one thread: the thread that calls `run`.

    All model compute stays on that single thread on purpose. PyTorch's CPU thread pool
    belongs to the thread that first uses it, and a second thread's pool competes with the
    first one's spinning workers: measured on Qwen2.5-0.5B's shape, a decode step took
    58 ms on the thread that profiled the model and 75 ms on another one.
    """

    def __init__(self, engines: list):
        self.engines = engines
        self.cv = threading.Condition()
        self._stop = False
        for e in engines:
            e._cv = self.cv

    def run(self) -> None:
        while True:
            with self.cv:
                while not self._stop and not any(e.has_work() for e in self.engines):
                    self.cv.wait(timeout=0.5)
                if self._stop:
                    return
            ran = False
            for e in self.engines:
                e.poll()
                ran |= e.step()
            if not ran:  # work is queued but nothing could run this instant
                time.sleep(0.002)

    def stop(self) -> None:
        with self.cv:
            self._stop = True
            self.cv.notify_all()


def encode_chat(tokenizer, messages: list[dict]) -> list[int]:
    """Prompt token ids for a chat, via the model's own chat template.

    Base models without a template get a plain "role: content" transcript.
    """
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return tokenizer(text, add_special_tokens=False)["input_ids"]
    text = "".join(f"{m['role']}: {m['content']}\n" for m in messages) + "assistant:"
    return tokenizer(text)["input_ids"]
