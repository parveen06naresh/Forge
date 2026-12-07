"""Executor: turns a scheduled batch into one packed model step, runs it, samples tokens."""
from __future__ import annotations

import time

import torch

from .kv_cache import PagedKVCache
from .model import PagedLM, StepInput
from .request import Request

Batch = list[tuple[Request, int]]  # (request, tokens it contributes this step)


def sample(logits: torch.Tensor, temperature: torch.Tensor, top_p: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Greedy where temperature == 0, else temperature + nucleus (top-p) sampling. logits: [S, V]."""
    greedy = logits.argmax(-1)
    hot = temperature > 0
    if not bool(hot.any()):
        return greedy
    lg = logits[hot] / temperature[hot, None]
    probs = torch.softmax(lg, dim=-1)
    sp, si = probs.sort(dim=-1, descending=True)
    keep = (sp.cumsum(-1) - sp) < top_p[hot, None]  # smallest prefix whose mass reaches top_p
    sp = sp * keep
    pick = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=gen).squeeze(-1)
    out = greedy.clone()
    out[hot] = si.gather(-1, pick[:, None]).squeeze(-1)
    return out


class Executor:
    def __init__(self, model: PagedLM, cache: PagedKVCache, seed: int = 0):
        self.model = model
        self.cache = cache
        self.gen = torch.Generator(device=model.device).manual_seed(seed)

    def build_input(self, batch: Batch) -> StepInput:
        ids, pos, slots, spans, tables, lens = [], [], [], [], [], []
        off = 0
        for r, n in batch:
            if r.in_prefill:
                start = r.num_prefilled
                ids.extend(r.prompt_ids[start:start + n])
            else:
                start = r.context_len
                ids.append(r.output_ids[-1])
            end = start + n
            pos.extend(range(start, end))
            slots.extend(self.cache.slots(r.blocks, start, end))
            tables.append(r.blocks)
            lens.append(end)
            spans.append((off, off + n))
            off += n
        dev = self.model.device
        return StepInput(
            token_ids=torch.tensor(ids, device=dev),
            positions=torch.tensor(pos, device=dev),
            slot_mapping=torch.tensor(slots, device=dev),
            seq_spans=spans,
            block_tables=tables,
            ctx_lens=lens,
            logits_idx=torch.tensor([b - 1 for _, b in spans], device=dev),
        )

    def run(self, batch: Batch) -> tuple[float, list[tuple[Request, int]]]:
        """Execute one step. Returns (seconds, [(request, new_token)] for requests that sampled).

        A prefill chunk that does not finish its prompt samples nothing; the chunk that
        does finish it produces the request's first token.
        """
        t0 = time.perf_counter()
        inp = self.build_input(batch)
        logits = self.model.forward(inp, self.cache.k, self.cache.v)
        temp = torch.tensor([r.params.temperature for r, _ in batch], device=logits.device)
        top_p = torch.tensor([r.params.top_p for r, _ in batch], device=logits.device)
        toks = sample(logits, temp, top_p, self.gen).tolist()
        t1 = time.perf_counter()
        produced = []
        for (r, n), tok in zip(batch, toks):
            if r.in_prefill:
                r.num_prefilled += n
                if r.in_prefill:
                    continue
            r.output_ids.append(tok)
            r.token_times.append(t1)
            produced.append((r, tok))
        return t1 - t0, produced
