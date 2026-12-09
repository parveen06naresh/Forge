"""Forge benchmarks. Each starts the real server as a subprocess, drives it over HTTP,
and writes JSON to results/. Exact commands are in the README.

    python -m benchmarks.bench throughput --model models/qwen2.5-0.5b-shape
    python -m benchmarks.bench slo        --model models/qwen2.5-0.5b-shape
    python -m benchmarks.bench router     --small models/forge-s --large models/forge-l --router results/router_policy.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np

from .client import closed_loop, open_loop, summarize
from .tasks import dataset

ROOT = Path(__file__).resolve().parent.parent


class Server:
    """`python -m forge serve ...` in a subprocess, up until the context exits."""

    def __init__(self, args: list[str], port: int, log: Path):
        self.args, self.port, self.log = args, port, log
        self.url = f"http://127.0.0.1:{port}"

    def __enter__(self) -> Server:
        self.fh = open(self.log, "w")
        self.proc = subprocess.Popen([sys.executable, "-m", "forge", "serve", "--port", str(self.port), *self.args],
                                     cwd=ROOT, stdout=self.fh, stderr=subprocess.STDOUT)
        deadline = time.time() + 900
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with code {self.proc.returncode}; see {self.log}")
            try:
                if httpx.get(self.url + "/health", timeout=1).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"server did not come up; see {self.log}")

    def get(self, path: str) -> dict:
        return httpx.get(self.url + path, timeout=10).json()

    def __exit__(self, *exc) -> None:
        self.proc.send_signal(signal.SIGINT)
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.fh.close()


def machine(device: str = "cpu", dtype: str = "float32") -> dict:
    import torch

    cpu = platform.processor() or "unknown"
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        try:  # macOS: the chip name, e.g. "Apple M2"
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 check=True).stdout.strip() or cpu
        except (OSError, subprocess.CalledProcessError):
            pass
    gpu = None
    if device.startswith("cuda") and torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    elif device == "mps":
        gpu = "Apple GPU (MPS)"
    return {"cpu": cpu, "gpu": gpu, "cores": os.cpu_count(), "torch_threads": torch.get_num_threads(), "os": platform.platform(),
            "python": platform.python_version(), "torch": torch.__version__, "device": device, "dtype": dtype}


def device_args(a) -> list[str]:
    return ["--device", a.device, "--dtype", a.dtype]


SERVER_ARGS = {  # throughput servers: the SLO controller is off so it measures raw engine speed
    "forge": ["--slo-controller", "off"],
    "forge-eager": ["--slo-controller", "off", "--compile", "off"],
    "naive": ["--baseline"],
}


def filler_prompts(n: int, words: int, seed: int) -> list[str]:
    """Varied plain-text prompts of about `words` words each."""
    rng = random.Random(seed)
    base = [p for p, *_ in dataset(4000, seed)]
    out = []
    for _ in range(n):
        parts, count = [], 0
        while count < words:
            s = rng.choice(base)
            parts.append(s)
            count += len(s.split())
        out.append(" ".join(parts))
    return out


def save(path: str, data: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2))
    print(f"wrote {path}", flush=True)


# --------------------------------------------------------------------- 1-3: throughput, TTFT, latency
def cmd_throughput(a) -> None:
    out = {"benchmark": "throughput", "machine": machine(a.device, a.dtype), "model": a.model, "prompt_words": a.prompt_words,
           "max_tokens": a.max_tokens, "usd_per_hour": a.usd_per_hour, "runs": []}
    prompts = filler_prompts(max(a.requests_per_level), a.prompt_words, seed=1)
    for server_kind in a.servers:
        extra = SERVER_ARGS[server_kind] + device_args(a)
        with Server(["--model", a.model, "--usd-per-hour", str(a.usd_per_hour), *extra], a.port,
                    ROOT / f"results/logs/throughput-{server_kind}.log") as srv:
            name = srv.get("/health")["models"][0]
            warm = [{"model": name, "messages": [{"role": "user", "content": p}], "max_tokens": 8, "ignore_eos": True}
                    for p in prompts[:2]]
            asyncio.run(closed_loop(srv.url, warm, 2))
            for conc, n in zip(a.concurrency, a.requests_per_level):
                bodies = [{"model": name, "messages": [{"role": "user", "content": p}], "max_tokens": a.max_tokens,
                           "temperature": 0, "ignore_eos": True} for p in prompts[:n]]
                res, wall = asyncio.run(closed_loop(srv.url, bodies, conc))
                s = summarize(res, wall, a.usd_per_hour)
                s.update(server=server_kind, concurrency=conc)
                out["runs"].append(s)
                print(json.dumps({k: s[k] for k in ("server", "concurrency", "requests", "failed", "tokens_per_s",
                                                    "ttft_p50_s", "ttft_p99_s", "itl_p50_s", "itl_p99_s")}), flush=True)
                save(a.out, out)


# --------------------------------------------------------------------- 5: SLO controller on vs off
def cmd_slo(a) -> None:
    out = {"benchmark": "slo", "machine": machine(a.device, a.dtype), "model": a.model, "requests": a.requests,
           "tpot_limit_s": a.tpot_ms / 1e3, "ttft_limit_s": a.ttft_ms / 1e3, "max_tokens": a.max_tokens,
           "long_frac": a.long_frac, "short_words": a.short_words, "long_words": a.long_words, "runs": []}
    for rate in a.rate:
        rng = np.random.default_rng(a.seed)
        gaps = rng.exponential(1.0 / rate, a.requests)
        arrivals = np.cumsum(gaps) - gaps[0]
        # Mixed prompt lengths: mostly short chat turns, some long documents (prefill pressure).
        long_mask = rng.random(a.requests) < a.long_frac
        short = filler_prompts(a.requests, a.short_words, seed=2)
        long = filler_prompts(a.requests, a.long_words, seed=3)
        for mode in ("off", "on"):
            args = ["--model", a.model, "--slo-controller", mode, "--slo-tpot-ms", str(a.tpot_ms),
                    "--slo-ttft-ms", str(a.ttft_ms), "--usd-per-hour", str(a.usd_per_hour), *device_args(a)]
            with Server(args, a.port, ROOT / f"results/logs/slo-{rate}-{mode}.log") as srv:
                name = srv.get("/health")["models"][0]
                asyncio.run(closed_loop(srv.url, [{"model": name, "messages": [{"role": "user", "content": short[0]}],
                                                   "max_tokens": 4, "ignore_eos": True}], 1))
                bodies = [{"model": name,
                           "messages": [{"role": "user", "content": long[i] if long_mask[i] else short[i]}],
                           "max_tokens": a.max_tokens, "temperature": 0, "ignore_eos": True} for i in range(a.requests)]
                res, wall = asyncio.run(open_loop(srv.url, bodies, arrivals.tolist()))
                ok = [r for r in res if r.ok]
                tpot_lim, ttft_lim = a.tpot_ms / 1e3, a.ttft_ms / 1e3
                in_tpot = [not r.itl or float(np.mean(r.itl)) <= tpot_lim for r in ok]
                in_ttft = [r.ttft <= ttft_lim for r in ok]
                itl = [g for r in ok for g in r.itl]
                s = summarize(res, wall, a.usd_per_hour)
                s.update(rate_rps=rate, controller=mode,
                         requests_within_slo=round(sum(x and y for x, y in zip(in_tpot, in_ttft)) / len(res), 4),
                         requests_within_tpot=round(sum(in_tpot) / len(res), 4),
                         requests_within_ttft=round(sum(in_ttft) / len(res), 4),
                         tokens_within_tpot=round(float(np.mean(np.array(itl) <= tpot_lim)), 4) if itl else None,
                         server_slo_status=srv.get("/v1/slo")[name])
                out["runs"].append(s)
                print(json.dumps({k: s[k] for k in ("rate_rps", "controller", "requests_within_slo",
                                                    "requests_within_tpot", "requests_within_ttft", "tokens_within_tpot",
                                                    "itl_p99_s", "ttft_p99_s", "tokens_per_s")}), flush=True)
                save(a.out, out)


# --------------------------------------------------------------------- 4: router cost and quality
def cmd_router(a) -> None:
    from .router import exact  # noqa: PLC0415 - avoids a circular import

    items = dataset(a.requests, seed=a.seed)
    out = {"benchmark": "router", "machine": machine(), "requests": a.requests, "concurrency": a.concurrency,
           "usd_per_hour": a.usd_per_hour, "router": a.router, "runs": []}
    both = ["--model", a.large, "--model", a.small, "--router", a.router]
    plans = [("naive", "large", ["--baseline", "--model", a.large]),
             ("forge", "small", both), ("forge", "large", both), ("forge", "auto", both)]
    for kind, target, args in plans:
        with Server([*args, "--usd-per-hour", str(a.usd_per_hour)], a.port,
                    ROOT / f"results/logs/router-{kind}-{target}.log") as srv:
            model = {"large": Path(a.large).name, "small": Path(a.small).name, "auto": "auto"}[target]
            bodies = [{"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 32,
                       "temperature": 0} for p, *_ in items]
            res, wall = asyncio.run(closed_loop(srv.url, bodies, a.concurrency))
            s = summarize(res, wall, a.usd_per_hour)
            correct = [r.ok and exact(r.text, ans) for r, (_, ans, *_) in zip(res, items)]
            routed = {}
            for r in res:
                routed[r.model] = routed.get(r.model, 0) + 1
            s.update(server=kind, model=model, accuracy=round(float(np.mean(correct)), 4), routed_to=routed)
            out["runs"].append(s)
            print(json.dumps({k: s[k] for k in ("server", "model", "accuracy", "routed_to", "tokens_per_s",
                                                "usd_per_1m_tokens")}), flush=True)
            save(a.out, out)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m benchmarks.bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--port", type=int, default=8100)
    common.add_argument("--usd-per-hour", type=float, default=0.179)
    common.add_argument("--device", default="cpu", help="cpu, mps or cuda: passed to every server")
    common.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])

    t = sub.add_parser("throughput", parents=[common])
    t.add_argument("--model", required=True)
    t.add_argument("--servers", nargs="+", default=["forge", "naive"], choices=list(SERVER_ARGS))
    t.add_argument("--concurrency", type=int, nargs="+", default=[1, 16, 64])
    t.add_argument("--requests-per-level", type=int, nargs="+", default=[8, 32, 64])
    t.add_argument("--prompt-words", type=int, default=60)
    t.add_argument("--max-tokens", type=int, default=64)
    t.add_argument("--out", default="results/throughput.json")

    s = sub.add_parser("slo", parents=[common])
    s.add_argument("--model", required=True)
    s.add_argument("--rate", type=float, nargs="+", default=[0.5, 1.0], help="Poisson arrival rates, requests/s")
    s.add_argument("--requests", type=int, default=120)
    s.add_argument("--tpot-ms", type=float, default=250)
    s.add_argument("--ttft-ms", type=float, default=10000)
    s.add_argument("--max-tokens", type=int, default=48)
    s.add_argument("--long-frac", type=float, default=0.25)
    s.add_argument("--short-words", type=int, default=30)
    s.add_argument("--long-words", type=int, default=300)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="results/slo.json")

    r = sub.add_parser("router", parents=[common])
    r.add_argument("--small", required=True)
    r.add_argument("--large", required=True)
    r.add_argument("--router", required=True)
    r.add_argument("--requests", type=int, default=2000)
    r.add_argument("--concurrency", type=int, default=16)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--out", default="results/router_bench.json")

    a = ap.parse_args()
    {"throughput": cmd_throughput, "slo": cmd_slo, "router": cmd_router}[a.cmd](a)


if __name__ == "__main__":
    main()
