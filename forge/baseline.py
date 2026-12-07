"""The naive baseline: a sequential server built on plain Hugging Face `transformers`.

One request at a time, in arrival order, with the standard contiguous KV cache
(`past_key_values`): no batching, no chunked prefill, no paging. This is what serving a
model "the simple way" looks like, and it is what Forge is benchmarked against when vLLM
is not installed. It exposes the same submit/abort interface as `forge.engine.Engine`,
so both run behind the identical API server and benchmark client.
"""
from __future__ import annotations

import logging
import threading
import time
import traceback
from collections import deque

import torch

from .engine import eos_ids, load_tokenizer
from .executor import sample
from .metrics import Metrics
from .model import ModelLoadError
from .request import Request, SamplingParams

log = logging.getLogger("forge.baseline")


class NaiveEngine:
    slo = None

    def __init__(self, name: str, path: str, dtype: torch.dtype = torch.float32, usd_per_hour: float = 0.179,
                 seed: int = 0, device: str = "cpu"):
        from transformers import AutoModelForCausalLM

        self.name = name
        self.tokenizer = load_tokenizer(path)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
        except Exception as e:  # noqa: BLE001
            raise ModelLoadError(f"cannot load weights for {path!r}: {e}") from e
        self.stop_ids = eos_ids(path, self.tokenizer)
        self.max_len = self.model.config.max_position_embeddings
        self.metrics = Metrics(name, usd_per_hour)
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self._cv = threading.Condition()
        self._queue: deque[Request] = deque()
        self._aborted: set[int] = set()
        self._next_rid = 0
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name=f"forge-naive-{name}", daemon=True)

    def start(self) -> NaiveEngine:
        self._thread.start()
        return self

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout=10)

    def submit(self, prompt_ids: list[int], params: SamplingParams, on_token) -> Request:
        if not prompt_ids:
            raise ValueError("the prompt is empty")
        if len(prompt_ids) + params.max_tokens > self.max_len:
            raise ValueError(f"prompt + max_tokens exceeds the model's context length {self.max_len}")
        if not params.ignore_eos:
            params.stop_token_ids = tuple(sorted(set(params.stop_token_ids) | set(self.stop_ids)))
        with self._cv:
            r = Request(self._next_rid, list(prompt_ids), params, on_token=on_token)
            self._next_rid += 1
            self._queue.append(r)
            self._cv.notify()
        return r

    def abort(self, r: Request) -> None:
        with self._cv:
            self._aborted.add(r.rid)

    @torch.inference_mode()
    def _generate(self, r: Request) -> None:
        dev = self.device
        temp = torch.tensor([r.params.temperature], device=dev)
        top_p = torch.tensor([r.params.top_p], device=dev)
        ids = torch.tensor([r.prompt_ids], device=dev)
        past = None
        while True:
            t0 = time.perf_counter()
            out = self.model(input_ids=ids, past_key_values=past, use_cache=True)
            past = out.past_key_values
            tok = int(sample(out.logits[:, -1].float(), temp, top_p, self.gen)[0])
            t1 = time.perf_counter()
            self.metrics.on_step(t1 - t0, ids.shape[1])
            r.output_ids.append(tok)
            r.token_times.append(t1)
            reason = ("stop" if tok in r.params.stop_token_ids else
                      "length" if len(r.output_ids) >= r.params.max_tokens else
                      "abort" if r.rid in self._aborted else None)
            if reason:
                r.finish_reason, r.finish_time = reason, t1
                self.metrics.on_finish(r, None)
            if r.on_token is not None and reason != "abort":
                r.on_token(tok, reason)
            if reason:
                return
            ids = torch.tensor([[tok]], device=dev)

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not (self._stop or self._queue):
                    self._cv.wait()
                if self._stop:
                    return
                r = self._queue.popleft()
            if r.rid in self._aborted:
                continue
            try:
                self._generate(r)
            except Exception:  # noqa: BLE001
                log.error("baseline failed on request %d:\n%s", r.rid, traceback.format_exc())
                r.finish_reason = "error"
                if r.on_token is not None:
                    r.on_token(None, "error")
