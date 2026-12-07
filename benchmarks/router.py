"""Train and certify Forge's router (Thrift's Ladder) on the two local models.

    python -m benchmarks.router --small models/forge-s --large models/forge-l

1. Serve both models with Forge and ask each one every training and calibration prompt
   (greedy decoding). Quality is exact match, so it is measured, not judged.
2. Fit one scorer for the small model: P(small answers as well as large) from the prompt.
3. Learn-then-Test on held-out calibration prompts picks the routing threshold so the
   accuracy loss versus always-large is at most epsilon with probability 1 - delta.
Writes results/router_policy.json (load with `forge serve --router`) and
results/router_calibration.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

from forge.router import Ladder

from .bench import ROOT, Server, machine, save
from .client import closed_loop
from .tasks import dataset


def exact(text: str, answer: str) -> bool:
    return text.strip() == answer


def answers(url: str, model: str, prompts: list[str], concurrency: int) -> list[str]:
    bodies = [{"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 16, "temperature": 0}
              for p in prompts]
    res, _ = asyncio.run(closed_loop(url, bodies, concurrency))
    bad = [r.error for r in res if not r.ok]
    if bad:
        raise RuntimeError(f"{len(bad)} requests failed, e.g. {bad[0]}")
    return [r.text for r in res]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", required=True)
    ap.add_argument("--large", required=True)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-cal", type=int, default=1500)
    ap.add_argument("--epsilon", type=float, default=0.02)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--out", default="results/router_policy.json")
    a = ap.parse_args()

    train, cal = dataset(a.n_train, seed=11), dataset(a.n_cal, seed=12)
    names = [Path(a.small).name, Path(a.large).name]
    Q = {}
    with Server(["--model", a.small, "--model", a.large], a.port, ROOT / "results/logs/router-train.log") as srv:
        for split, items in (("train", train), ("cal", cal)):
            prompts = [p for p, *_ in items]
            Q[split] = np.array([[exact(t, ans) for t, (_, ans, *_) in zip(answers(srv.url, m, prompts, a.concurrency),
                                                                         items)] for m in names], dtype=float).T
            print(f"{split}: accuracy {dict(zip(names, Q[split].mean(0).round(4)))}", flush=True)

    ladder = Ladder(models=names)
    ladder.fit([p for p, *_ in train], Q["train"])
    cert = ladder.calibrate([p for p, *_ in cal], Q["cal"], epsilon=a.epsilon, delta=a.delta)
    ladder.meta = {"trained_on": a.n_train, "calibrated_on": a.n_cal}
    ladder.save(a.out)
    S = ladder.scores([p for p, *_ in cal])
    pick = Ladder.choose(S, ladder.threshold)
    report = {
        "machine": machine(), "models": names, "epsilon": a.epsilon, "delta": a.delta,
        "train_accuracy": dict(zip(names, Q["train"].mean(0).round(4).tolist())),
        "cal_accuracy": dict(zip(names, Q["cal"].mean(0).round(4).tolist())),
        "certificate": cert.to_dict(),
        "cal_share_to_small": round(float(np.mean(pick == 0)), 4),
        "cal_routed_accuracy": round(float(Q["cal"][np.arange(len(pick)), pick].mean()), 4),
        "by_family": {},
    }
    for fam in ("add", "sub", "reverse", "sort"):
        idx = [i for i, it in enumerate(cal) if it[2] == fam]
        report["by_family"][fam] = {"share_to_small": round(float(np.mean(pick[idx] == 0)), 4),
                                    **{m: round(float(Q["cal"][idx, k].mean()), 4) for k, m in enumerate(names)}}
    save(str(Path(a.out).with_name("router_calibration.json")), report)
    print(json.dumps(report["certificate"]), flush=True)


if __name__ == "__main__":
    main()
