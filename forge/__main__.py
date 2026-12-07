"""Command line: `python -m forge serve --model <hf-id-or-path> [...]`."""
from __future__ import annotations

import argparse
import logging
import signal
import sys
from pathlib import Path

import torch

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def served_name(spec: str) -> str:
    p = Path(spec)
    return p.name if p.exists() else spec


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m forge", description="Forge: an LLM inference server")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="start the OpenAI-compatible server")
    s.add_argument("--model", action="append", required=True,
                   help="Hugging Face model id or local path; repeat to serve several models (the router picks)")
    s.add_argument("--router", help="router policy JSON (from benchmarks/router.py); enables model='auto'")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--dtype", choices=list(DTYPES), default="float32")
    s.add_argument("--device", default="cpu")
    s.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    s.add_argument("--kv-cache-tokens", type=int, default=32768, help="paged KV cache capacity per model")
    s.add_argument("--block-size", type=int, default=16, help="tokens per KV block")
    s.add_argument("--max-num-seqs", type=int, default=64, help="most requests in one batch")
    s.add_argument("--max-step-tokens", type=int, default=512, help="most tokens in one engine step")
    s.add_argument("--max-model-len", type=int, help="cap the context length")
    s.add_argument("--max-tokens-default", type=int, default=256, help="max_tokens when a request omits it")
    s.add_argument("--slo-tpot-ms", type=float, default=250.0, help="per-token latency limit (ms)")
    s.add_argument("--slo-ttft-ms", type=float, default=5000.0, help="time-to-first-token limit (ms)")
    s.add_argument("--slo-controller", choices=["on", "off"], default="on")
    s.add_argument("--profile-steps", type=int, default=48, help="timed steps used to fit the latency model")
    s.add_argument("--usd-per-hour", type=float, default=0.179,
                   help="machine price for cost metrics (default: AWS c7i.xlarge on-demand, us-east-1)")
    s.add_argument("--compile", choices=["on", "off"], default="on",
                   help="run the graph compiler (operator fusion + generated kernels) on each model")
    s.add_argument("--baseline", action="store_true", help="serve with the naive sequential engine instead")
    s.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("forge")
    if args.threads:
        torch.set_num_threads(args.threads)

    from .baseline import NaiveEngine
    from .engine import Engine
    from .model import ModelLoadError
    from .router import load_policy

    engines = {}
    try:
        for spec in args.model:
            name = served_name(spec)
            if name in engines:
                raise ModelLoadError(f"model {name!r} is listed twice")
            log.info("loading %s%s", spec, " (naive baseline)" if args.baseline else "")
            if args.baseline:
                engines[name] = NaiveEngine(name, spec, DTYPES[args.dtype], args.usd_per_hour, args.seed, args.device)
            else:
                engines[name] = Engine.build(
                    name, spec, dtype=DTYPES[args.dtype], device=args.device, kv_cache_tokens=args.kv_cache_tokens,
                    block_size=args.block_size, max_num_seqs=args.max_num_seqs,
                    max_step_tokens=args.max_step_tokens, tpot_limit=args.slo_tpot_ms / 1e3,
                    ttft_limit=args.slo_ttft_ms / 1e3, slo_controller=args.slo_controller == "on",
                    profile_steps=args.profile_steps, usd_per_hour=args.usd_per_hour,
                    max_model_len=args.max_model_len, compile=args.compile == "on", seed=args.seed)
        router = None
        if args.router:
            try:
                router = load_policy(args.router)
            except (OSError, ValueError, KeyError) as e:
                raise ModelLoadError(f"cannot load router {args.router!r}: {e}") from e
            missing = [t for t in router.tiers if t not in engines]
            if missing:
                raise ModelLoadError(f"router tiers {missing} are not among the served models {list(engines)}")
    except ModelLoadError as e:
        print(f"forge: error: {e}", file=sys.stderr)
        return 1

    import threading

    import uvicorn

    from .engine import EngineLoop
    from .server import create_app

    app = create_app(engines, router, args.max_tokens_default)
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning"))
    log.info("serving %s on http://%s:%d", ", ".join(engines), args.host, args.port)
    if args.baseline:
        for e in engines.values():
            e.start()
        try:
            server.run()
        finally:
            for e in engines.values():
                e.stop()
        return 0

    # Model compute runs on this (main) thread; HTTP runs on a second thread.
    loop = EngineLoop(list(engines.values()))
    http = threading.Thread(target=server.run, name="forge-http", daemon=True)
    http.start()
    stop = threading.Event()

    def watch_http():  # if the HTTP server stops (e.g. port in use), stop the engine loop too
        http.join()
        stop.set()
        loop.stop()

    threading.Thread(target=watch_http, daemon=True).start()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: loop.stop())
    loop.run()
    server.should_exit = True
    http.join(timeout=10)
    return 0 if not stop.is_set() or server.started else 1


if __name__ == "__main__":
    sys.exit(main())
