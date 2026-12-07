"""Check that Forge computes the same thing on every device before trusting its speed numbers.

    python -m benchmarks.verify_device --model Qwen/Qwen2.5-0.5B-Instruct --devices cpu mps

For a set of chat prompts, the reference is Hugging Face `transformers` on CPU in float32
(greedy). Each Forge configuration (device x dtype x compiled/eager) generates greedily through
the real paged executor, and we record: the first-token logits' max difference relative to the
reference, how many generated tokens match the reference before the first divergence, and the
decoded text. Writes results/<out>.json.
"""
from __future__ import annotations

import argparse
import time

import torch

from forge.compiler import compile_model
from forge.engine import encode_chat, load_tokenizer
from forge.executor import Executor
from forge.kv_cache import PagedKVCache
from forge.model import PagedLM
from forge.request import Request, SamplingParams

from .bench import machine, save

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain what a KV cache is in a transformer, in two sentences.",
    "List three prime numbers greater than 50.",
    "Translate to Spanish: The weather is nice today.",
    "Why is the sky blue? Keep it short.",
]


def forge_generate(model: PagedLM, forward, prompts: list[list[int]], n_new: int):
    """All prompts in one continuous batch (prefill chunks of 64), greedy."""
    cache = PagedKVCache.for_budget(model.cfg, 8192, 16, model.dtype, model.device)
    ex = Executor(model, cache)
    first = {}

    def spy(inp, k, v):
        out = forward(inp, k, v)
        for (r, _), row in zip(cur, out):
            if r.rid not in first and not r.in_prefill_after_this:
                first[r.rid] = row.float().cpu().clone()  # the compiled program reuses its output buffer
        return out

    model.forward = spy
    reqs = [Request(i, p, SamplingParams(max_tokens=n_new, temperature=0.0)) for i, p in enumerate(prompts)]
    for r in reqs:
        r.blocks = cache.allocate(r.footprint)
    t0 = time.perf_counter()
    while any(len(r.output_ids) < n_new for r in reqs):
        cur = [(r, min(64, r.remaining_prefill) if r.in_prefill else 1) for r in reqs if len(r.output_ids) < n_new]
        for r, n in cur:
            r.in_prefill_after_this = r.in_prefill and r.remaining_prefill > n
        ex.run(cur)
    return [r.output_ids for r in reqs], [first[r.rid] for r in reqs], time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--devices", nargs="+", default=["cpu"])
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--out", default="results/verify_device.json")
    a = ap.parse_args()
    tok = load_tokenizer(a.model)
    prompts = [encode_chat(tok, [{"role": "user", "content": p}]) for p in PROMPTS]

    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    ref_toks, ref_first = [], []
    with torch.inference_mode():
        for p in prompts:
            ids = torch.tensor([p])
            ref_first.append(hf(ids).logits[0, -1].float())
            g = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=a.max_tokens, do_sample=False)
            ref_toks.append(g[0, len(p):].tolist())   # ends at EOS or max_tokens
    del hf

    out = {"benchmark": "verify_device", "machine": machine(",".join(a.devices)), "model": a.model,
           "max_tokens": a.max_tokens, "reference": "transformers, cpu, float32, greedy",
           "prompts": PROMPTS, "reference_text": [tok.decode(t) for t in ref_toks], "configs": []}
    configs = []
    for dev in a.devices:
        configs += [(dev, "float32", False), (dev, "float32", True)]
        if dev != "cpu":
            configs += [(dev, "float16", True)]
    for dev, dt, compiled in configs:
        model = PagedLM.from_pretrained(a.model, device=dev, dtype=getattr(torch, dt))
        fwd = compile_model(model).forward if compiled else model.forward
        toks, first, secs = forge_generate(model, fwd, prompts, a.max_tokens)
        prefix = []
        for i, (t, r) in enumerate(zip(toks, ref_toks)):
            k = next((j for j, (x, y) in enumerate(zip(t, r)) if x != y), len(r))
            prefix.append(k)
            toks[i] = t[:len(r)]   # Forge was not told to stop at EOS; compare the same span
        diffs = [float((f - r).abs().max() / r.abs().max()) for f, r in zip(first, ref_first)]
        row = {"device": dev, "dtype": dt, "compiled": compiled,
               "first_token_argmax_matches": sum(int(f.argmax() == r.argmax()) for f, r in zip(first, ref_first)),
               "max_rel_logit_diff": max(diffs), "tokens_matching_before_divergence": prefix,
               "reference_lengths": [len(r) for r in ref_toks],
               "identical_sequences": sum(p == len(r) for p, r in zip(prefix, ref_toks)), "of": len(prompts),
               "seconds": round(secs, 2), "text": [tok.decode(t) for t in toks]}
        out["configs"].append(row)
        print({k: row[k] for k in ("device", "dtype", "compiled", "identical_sequences", "of",
                                   "tokens_matching_before_divergence", "max_rel_logit_diff", "seconds")}, flush=True)
        save(a.out, out)
        del model


if __name__ == "__main__":
    main()
