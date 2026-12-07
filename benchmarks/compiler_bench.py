"""Eager vs compiled forward pass, same process, interleaved so drift hits both equally.

    python -m benchmarks.compiler_bench --model models/qwen2.5-0.5b-shape

Two copies of the model are loaded: one runs Forge's eager executor, one the compiled
program. For each step shape they alternate for `--reps` rounds; we report medians.
Writes results/compiler.json.
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch

from forge.compiler import compile_model
from forge.executor import Executor
from forge.kv_cache import PagedKVCache
from forge.model import PagedLM
from forge.request import Request, SamplingParams

from .bench import machine, save


def step(model: PagedLM, cache: PagedKVCache, kind: str, n: int, ctx: int):
    """A StepInput for `n` decode tokens at context `ctx`, or one prompt chunk of `n` tokens."""
    ex = Executor(model, cache)
    reqs = []
    if kind == "decode":
        for i in range(n):
            r = Request(i, [1] * (ctx - 1), SamplingParams(max_tokens=2))
            r.num_prefilled, r.output_ids = ctx - 1, [5]
            reqs.append((r, 1))
    else:
        reqs.append((Request(0, list(range(n)), SamplingParams(max_tokens=1)), n))
    for r, _ in reqs:
        r.blocks = cache.allocate(r.footprint)
    return ex.build_input(reqs), reqs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--out", default="results/compiler.json")
    a = ap.parse_args()
    dt = getattr(torch, a.dtype)
    eager = PagedLM.from_pretrained(a.model, device=a.device, dtype=dt)
    comp = PagedLM.from_pretrained(a.model, device=a.device, dtype=dt)
    cm = compile_model(comp)
    caches = {k: PagedKVCache.for_budget(eager.cfg, 32768, 16, dt, a.device) for k in ("eager", "compiled")}

    def sync():  # GPU kernels are asynchronous: time to completion, not to launch
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        elif a.device == "mps":
            torch.mps.synchronize()
    shapes = [("decode", 1, 200), ("decode", 16, 200), ("decode", 64, 200), ("prefill", 128, 0), ("prefill", 512, 0)]
    out = {"benchmark": "compiler", "machine": machine(a.device, a.dtype), "model": a.model, "reps": a.reps,
           "compile": cm.report.to_dict(), "shapes": []}
    for kind, n, ctx in shapes:
        ie, re_ = step(eager, caches["eager"], kind, n, ctx)
        ic, rc = step(comp, caches["compiled"], kind, n, ctx)
        with torch.inference_mode():
            le, lc = eager.forward(ie, caches["eager"].k, caches["eager"].v), cm.forward(ic, caches["compiled"].k,
                                                                                         caches["compiled"].v)
        err = float((le.float() - lc.float()).abs().max() / le.float().abs().max())
        te, tc = [], []
        for _ in range(a.reps):
            for fn, inp, cache, ts in ((eager.forward, ie, caches["eager"], te), (cm.forward, ic, caches["compiled"], tc)):
                sync()
                t0 = time.perf_counter()
                fn(inp, cache.k, cache.v)
                sync()
                ts.append(time.perf_counter() - t0)
        for c, reqs in ((caches["eager"], re_), (caches["compiled"], rc)):
            for r, _ in reqs:
                c.free(r.blocks)
        row = {"kind": kind, "tokens": n, "context": ctx, "eager_ms": round(statistics.median(te) * 1e3, 2),
               "compiled_ms": round(statistics.median(tc) * 1e3, 2), "max_rel_logit_diff": err}
        row["speedup"] = round(row["eager_ms"] / row["compiled_ms"], 3)
        out["shapes"].append(row)
        print(row, flush=True)
    save(a.out, out)


if __name__ == "__main__":
    main()
