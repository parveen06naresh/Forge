"""Print the README's result tables straight from results/*.json.

    python -m benchmarks.report
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT_RESULTS = Path(__file__).resolve().parent.parent / "results"
R = ROOT_RESULTS


def ms(x):
    return "n/a" if x is None else f"{x * 1e3:,.0f} ms"


def s(x):
    return "n/a" if x is None else f"{x:,.2f} s"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def throughput() -> None:
    d = json.loads((R / "throughput.json").read_text())
    runs = {(r["server"], r["concurrency"]): r for r in d["runs"]}
    levels = sorted({c for _, c in runs})
    print("| Concurrent users | Forge tok/s | Naive tok/s | Speedup | Forge TTFT p50 / p99 | Naive TTFT p50 / p99 "
          "| Forge per-token p50 / p99 | Naive per-token p50 / p99 | Forge $/1M tok | Naive $/1M tok |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for c in levels:
        f, n = runs.get(("forge", c)), runs.get(("naive", c))
        if not f or not n:
            continue
        print(f"| {c} | {f['tokens_per_s']:.1f} | {n['tokens_per_s']:.1f} | {f['tokens_per_s'] / n['tokens_per_s']:.1f}x "
              f"| {s(f['ttft_p50_s'])} / {s(f['ttft_p99_s'])} | {s(n['ttft_p50_s'])} / {s(n['ttft_p99_s'])} "
              f"| {ms(f['itl_p50_s'])} / {ms(f['itl_p99_s'])} | {ms(n['itl_p50_s'])} / {ms(n['itl_p99_s'])} "
              f"| ${f['usd_per_1m_tokens']:.2f} | ${n['usd_per_1m_tokens']:.2f} |")
    print()


def compile_on_off() -> None:
    d = json.loads((R / "throughput.json").read_text())
    runs = {(r["server"], r["concurrency"]): r for r in d["runs"]}
    levels = sorted({c for k, c in runs if k == "forge-eager"})
    if not levels:
        return
    print("| Concurrent users | Compiled tok/s | Eager tok/s | Change | Compiled per-token p50 | Eager per-token p50 |")
    print("|---|---|---|---|---|---|")
    for c in levels:
        f, e = runs.get(("forge", c)), runs.get(("forge-eager", c))
        if f and e:
            print(f"| {c} | {f['tokens_per_s']:.1f} | {e['tokens_per_s']:.1f} "
                  f"| {100 * (f['tokens_per_s'] / e['tokens_per_s'] - 1):+.1f}% | {ms(f['itl_p50_s'])} | {ms(e['itl_p50_s'])} |")
    print()


def compiler() -> None:
    d = json.loads((R / "compiler.json").read_text())
    c = d["compile"]
    real = lambda ops: sum(v for k, v in ops.items() if k not in ("param", "slice_cols"))  # noqa: E731
    print(f"Backend {c['backend']}: {real(c['ops_before'])} -> {real(c['ops_after'])} operators, "
          f"{len(c['kernels'])} generated kernels, compiled in {c['compile_seconds']} s; activation memory "
          f"{c['planned_bytes_per_token']:,} bytes/token planned vs {c['unplanned_bytes_per_token']:,} unplanned.\n")
    print("| Step | Eager | Compiled | Speedup | Max relative logit difference |")
    print("|---|---|---|---|---|")
    for r in d["shapes"]:
        what = (f"decode, {r['tokens']} sequence{'s' if r['tokens'] > 1 else ''} at context {r['context']}"
                if r["kind"] == "decode" else f"prefill, {r['tokens']}-token prompt chunk")
        print(f"| {what} | {r['eager_ms']:.1f} ms | {r['compiled_ms']:.1f} ms | {r['speedup']:.3f}x "
              f"| {r['max_rel_logit_diff']:.1e} |")
    print()


def slo() -> None:
    d = json.loads((R / "slo.json").read_text())
    print(f"Limits: per-token (TPOT) {ms(d['tpot_limit_s'])}, TTFT {s(d['ttft_limit_s'])}; {d['requests']} requests per run.\n")
    print("| Load | Controller | Requests inside both limits | inside TPOT limit | inside TTFT limit "
          "| Tokens inside TPOT limit | Per-token p99 | TTFT p99 | Throughput | Server's own verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in d["runs"]:
        st = r["server_slo_status"]
        verdict = st["state"] + (f": {st['reason']}" if st["reason"] else "")
        print(f"| {r['rate_rps']} req/s | {r['controller']} | **{pct(r['requests_within_slo'])}** "
              f"| {pct(r['requests_within_tpot'])} | {pct(r['requests_within_ttft'])} | {pct(r['tokens_within_tpot'])} "
              f"| {ms(r['itl_p99_s'])} | {s(r['ttft_p99_s'])} | {r['tokens_per_s']:.1f} tok/s | {verdict} |")
    print()


def router() -> None:
    cal_path = R / "router_calibration.json"
    if not cal_path.exists():  # device runs (results/gpu, results/mps) reuse the committed router policy
        cal_path = ROOT_RESULTS / "router_calibration.json"
    cal = json.loads(cal_path.read_text())
    d = json.loads((R / "router_bench.json").read_text())
    print(f"Router certificate: epsilon {cal['epsilon']}, delta {cal['delta']}, calibrated on "
          f"{cal['certificate']['n_cal']} prompts; upper bound on accuracy loss {pct(cal['certificate']['risk_ucb'])}.\n")
    print("| Server | Model | Accuracy (exact match) | Routed to | Throughput | $ per 1M tokens |")
    print("|---|---|---|---|---|---|")
    for r in d["runs"]:
        routed = ", ".join(f"{k} {v}" for k, v in sorted(r["routed_to"].items()))
        print(f"| {r['server']} | {r['model']} | {pct(r['accuracy'])} | {routed} | {r['tokens_per_s']:.1f} tok/s "
              f"| ${r['usd_per_1m_tokens']:.3f} |")
    print()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT_RESULTS), help="directory of result JSON files")
    R = Path(ap.parse_args().results).resolve()
    for name, fn in (("throughput", throughput), ("compiler", compiler), ("compile on vs off, end to end", compile_on_off),
                     ("slo", slo), ("router", router)):
        try:
            print(f"### {name}\n")
            fn()
        except FileNotFoundError as e:
            print(f"(missing {e.filename})\n")
