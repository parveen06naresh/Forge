"""Continuous batching with chunked prefill (Pacer's scheduler, adapted).

Every step:
  * every running request that is generating contributes one decode token;
  * the remaining step budget is filled with prompt chunks (chunked prefill), so a long
    prompt never stalls the users who are mid-answer;
  * finished requests leave and waiting ones join between any two steps (continuous
    batching), as long as their whole KV footprint fits in the paged cache.

With the SLO controller on, the prefill budget and admission are set by the controller
(see forge/slo.py) and prompts are ordered by Moore-Hodgson. With it off, the budget is
a fixed number of tokens per step (the Sarathi-Serve / vLLM default) and order is FCFS.
"""
from __future__ import annotations

from .kv_cache import PagedKVCache
from .request import Request
from .slo import SLOController

Batch = list[tuple[Request, int]]


class Scheduler:
    def __init__(self, cache: PagedKVCache, controller: SLOController, max_num_seqs: int = 64,
                 max_step_tokens: int = 512):
        if max_num_seqs < 1 or max_step_tokens < 1:
            raise ValueError("max_num_seqs and max_step_tokens must be >= 1")
        self.cache = cache
        self.slo = controller
        self.max_num_seqs = max_num_seqs
        self.max_step_tokens = max_step_tokens

    def schedule(self, now: float, waiting: list[Request], running: list[Request]) -> Batch:
        decodes = [r for r in running if not r.in_prefill]
        dec_ctx = [r.context_len + 1 for r in decodes]
        cands = [r for r in running if r.in_prefill] + waiting
        if self.slo.enabled:
            cands = self.slo.order(now, cands)

        # Which prompts may run: already admitted ones, plus waiting ones whose KV footprint
        # fits, under the sequence cap, and (controller on) whose future decode still fits.
        is_running = set(map(id, running))
        free = self.cache.num_free
        n_seqs = len(running)
        future_ctx = list(dec_ctx) + [r.prompt_len + 1 for r in running if r.in_prefill]
        fits: list[Request] = []
        for r in cands:
            if id(r) in is_running:
                fits.append(r)
                continue
            need = self.cache.blocks_needed(r.footprint)
            if need > free or n_seqs >= self.max_num_seqs:
                break  # keep arrival/deadline order: no small request jumps a blocked one
            if self.slo.enabled and n_seqs > 0 and not self.slo.can_admit(future_ctx + [r.prompt_len + 1]):
                break
            free -= need
            n_seqs += 1
            future_ctx.append(r.prompt_len + 1)
            fits.append(r)

        hi = max(0, min(self.max_step_tokens - len(decodes), sum(r.remaining_prefill for r in fits)))
        if self.slo.enabled:
            budget = self.slo.prefill_budget([r.remaining_prefill for r in fits], [r.num_prefilled for r in fits],
                                             dec_ctx, hi)
            if budget == 0 and not decodes and fits:
                budget = min(hi, fits[0].remaining_prefill)
        else:
            budget = hi

        batch: Batch = [(r, 1) for r in decodes]
        for r in fits:
            if budget <= 0:
                break
            n = min(r.remaining_prefill, budget)
            if id(r) not in is_running:
                r.blocks = self.cache.allocate(r.footprint)
                waiting.remove(r)
                running.append(r)
            batch.append((r, n))
            budget -= n
        return batch
