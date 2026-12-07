# Forge

**An OpenAI-compatible LLM inference server, built from the engine up: continuous batching,
chunked prefill and a paged KV cache in our own code, a router that sends each request to the
cheapest model that answers it well, and an SLO controller that holds per-token latency under a
promised limit and says so when it cannot.**

By **Parveen Kumar Naresh Kumar (Crown)**. Forge reuses two of my earlier projects: the serving
engine and C++17 scheduling core of [Pacer](https://github.com/parveen06naresh/pacer-serve) and
the certified router of [Thrift](https://github.com/parveen06naresh/thrift).

## Results (measured, CPU only)

All numbers below were measured on a 4-core Intel Xeon cloud VM (2.1 GHz, no GPU), FP32, and are
printed from `results/*.json` by `python -m benchmarks.report`. Cost is the measured time
multiplied by $0.179/hour, the on-demand price of a 4-vCPU AWS c7i.xlarge in us-east-1.

**Model.** Hugging Face downloads were blocked on the build machine, so the speed benchmarks use
a model with exactly **Qwen2.5-0.5B's architecture and size (494M parameters) and random
weights** (`benchmarks/make_shape_model.py`). Speed depends only on the architecture, so these are
the latencies the real model gets on this machine; the text it writes is meaningless, so requests
use `ignore_eos` and a fixed 64 output tokens. **Baseline:** vLLM is not installed, so the
baseline is the naive server in `forge/baseline.py`: plain `transformers`, one request at a time,
standard KV cache, behind the same HTTP API and benchmark client.

### 1-4. Throughput, time to first token, per-token latency, cost

| Concurrent users | Forge tok/s | Naive tok/s | Speedup | Forge TTFT p50 / p99 | Naive TTFT p50 / p99 | Forge per-token p50 / p99 | Naive per-token p50 / p99 | Forge $/1M tok | Naive $/1M tok |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 15.2 | 14.0 | 1.1x | 0.30 s / 0.44 s | 0.49 s / 0.59 s | 60 ms / 91 ms | 64 ms / 94 ms | $3.28 | $3.56 |
| 16 | 70.5 | 13.7 | 5.2x | 2.18 s / 5.09 s | 69.23 s / 72.47 s | 157 ms / 1,077 ms | 64 ms / 96 ms | $0.70 | $3.64 |
| 64 | 102.0 | 13.6 | 7.5x | 10.57 s / 21.60 s | 147.55 s / 293.85 s | 315 ms / 1,342 ms | 65 ms / 93 ms | $0.49 | $3.65 |

What this shows: at 64 users Forge serves **7.5x the tokens per second** at **one seventh of the
cost per token**, and the median user waits 10.6 s for a first token instead of 148 s. The naive
server's per-token latency stays low because it serves one user at a time while everyone else
waits in line. Forge's p99 per-token latency in this run (1.3 s) is the cost of mixing 512-token
prompt chunks into decode steps with the SLO controller off; the controller fixes exactly that
(next table).

### 5. SLO controller on vs off

Open-loop Poisson arrivals, 120 requests per run, 25% long prompts (~300 words) and 75% short
ones (~30 words), 48 output tokens each. A request is inside the SLO if its first token came within
10 s and its mean time per output token was within 250 ms.

| Load | Controller | Requests inside both limits | inside TPOT limit | inside TTFT limit | Tokens inside TPOT limit | Per-token p99 | TTFT p99 | Throughput | Server's own verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 req/s | off | **92.5%** | 92.5% | 100.0% | 93.6% | 1,158 ms | 3.20 s | 21.0 tok/s | violated: p99 per-token latency 921 ms > limit 250 ms (SLO controller is off) |
| 0.5 req/s | on | **96.7%** | 100.0% | 96.7% | 99.8% | 230 ms | 25.47 s | 20.6 tok/s | violated: p99 TTFT 25.46 s > limit 10.00 s (overloaded: 0 requests waiting for capacity) |
| 1.0 req/s | off | **46.7%** | 46.7% | 100.0% | 79.4% | 1,248 ms | 3.22 s | 40.1 tok/s | violated: p99 per-token latency 1240 ms > limit 250 ms (SLO controller is off) |
| 1.0 req/s | on | **48.3%** | 100.0% | 48.3% | 99.5% | 242 ms | 149.17 s | 19.9 tok/s | violated: p99 TTFT 148.97 s > limit 10.00 s (overloaded: 0 requests waiting for capacity) |

The honest reading:

* **The per-token promise holds.** With the controller on, p99 per-token latency stayed under
  the 250 ms limit at both loads (230 and 242 ms) and every request met the TPOT limit. With it
  off, p99 was 1.2 s.
* **At 0.5 req/s the controller wins overall**: 96.7% of requests inside both limits vs 92.5%.
* **At 1 req/s the machine is overloaded** and the controller does not save the day: it keeps
  per-token latency, but long prompts queue (TTFT p99 149 s) and throughput halves, so the overall
  score is a tie (48.3% vs 46.7%). The server reports the violation itself (`GET /v1/slo`) instead
  of hiding it.
* These are single runs. Repeat runs move by several points: an earlier run of the same 1 req/s
  benchmark gave 23.3% (off) and 72.5% (on).

### Router: cost and quality

The two models here are the small ones trained in this repo (`forge-s`, 0.44M parameters; `forge-l`,
3.2M), scored by exact match on 2,000 fresh arithmetic, word-reversal and digit-sorting prompts,
16 concurrent users. The router was trained on 3,000 prompts and certified with Learn-then-Test on
1,500 more (epsilon 2 points, delta 0.1; upper bound on the accuracy loss: 1.9 points).

| Server | Model | Accuracy (exact match) | Routed to | Throughput | $ per 1M tokens |
|---|---|---|---|---|---|
| naive | forge-l | 99.4% | forge-l 2000 | 304.6 tok/s | $0.163 |
| forge | forge-s | 86.8% | forge-s 2000 | 1610.9 tok/s | $0.031 |
| forge | forge-l | 99.4% | forge-l 2000 | 1022.4 tok/s | $0.049 |
| forge | auto | 97.8% | forge-l 613, forge-s 1387 | 1148.5 tok/s | $0.043 |

* The router sent **69% of requests to the small model** and lost **1.6 points** of accuracy
  (97.8% vs 99.4%), inside the certified 2-point bound.
* Cost per token: **-73% vs the naive baseline** serving the large model, but only **-11% vs Forge
  serving the large model alone**. Routing two thirds of traffic to a model that is 36% cheaper
  should save more; it does not, because each model runs its own batch, so routing splits one big
  batch into two smaller, less efficient ones. With models this tiny, per-step overhead dominates.
  The gap widens with a real cost difference (e.g. a 0.5B vs a 7B model), which this machine
  cannot measure.
* An earlier 600-prompt evaluation of the same policy measured a 2.2-point loss (97.2% vs 99.3%),
  just over epsilon; the bound is on the expected loss, and 600 prompts is a noisy sample.

## Quick start

```bash
pip install -r requirements.txt                       # the C++17 core compiles on first start (~10 s)
python -m forge serve --model Qwen/Qwen2.5-0.5B-Instruct   # any Llama/Mistral/Qwen2/Qwen3 model, or a local path
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","stream":true,"messages":[{"role":"user","content":"Hello"}]}'
```

Offline, with the small model in this repo:

```bash
python -m forge serve --model models/forge-s
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"forge-s","stream":true,"messages":[{"role":"user","content":"Reverse the word: planet"}]}'
```

Any OpenAI client works (`base_url="http://localhost:8000/v1"`). Two models plus a router:
`python -m forge serve --model models/forge-s --model models/forge-l --router results/router_policy.json`,
then send `"model": "auto"`. Also served: `GET /v1/models`, `GET /v1/slo`, `GET /metrics`
(Prometheus), `GET /health`.

## Architecture

```
client ──HTTP──▶ API server (FastAPI, OpenAI /v1/chat/completions, SSE streaming)     forge/server.py
                    │  model="auto"
                    ▼
                 Router: cheapest model whose quality score clears a certified bar    forge/router.py  (from Thrift)
                    │
                    ▼  one engine per model, all stepped on the main thread           forge/engine.py
                 Scheduler: continuous batching + chunked prefill + KV admission      forge/scheduler.py (from Pacer)
                    │        ▲ prefill budget, admission, prompt order
                    │        │
                    │     SLO controller: latency model + online conformal bound      forge/slo.py     (from Pacer)
                    │        ▲ measured step time
                    ▼        │
                 Executor: packed step over a paged KV cache, sampling                forge/executor.py, forge/model.py
                    │
                 C++17 core: block allocator, budget search, Moore-Hodgson, ACI       forge/csrc/core.cpp (from Pacer)
                    │
                 Metrics: TTFT, per-token latency, throughput, $/1M tokens, SLO state  forge/metrics.py
```

* **Paged KV cache** (`forge/kv_cache.py`, `forge/model.py`). K/V live in fixed-size blocks;
  each sequence has a block table, the C++ allocator hands blocks out and takes them back, and
  attention gathers whole blocks. A request reserves its full footprint on admission, so no step
  can run out of memory and nothing is ever preempted.
* **Continuous batching + chunked prefill** (`forge/scheduler.py`). Every step runs one token for
  every generating request, then fills the rest of the step with prompt chunks. Requests join and
  leave between any two steps.
* **SLO controller** (`forge/slo.py`). A 7-feature step-latency model is fit at startup by timing
  random step shapes. Adaptive conformal inference (C++) keeps a bound on actual/predicted latency
  so at most 1% of steps exceed it, even when the machine drifts. Each step the controller picks
  the largest prompt chunk, and admits a new request only if, the predicted step still fits
  limit / bound. Prompts are ordered by Moore-Hodgson to minimise missed TTFT deadlines.
  `GET /v1/slo` compares what users actually saw with the limits and states the reason when it
  misses.
* **Router** (`forge/router.py`, `forge/risk.py`). Thrift's logistic scorer predicts whether the
  cheaper model will answer as well as the stronger one. Learn-then-Test sets the threshold so the
  accuracy loss vs always using the strong model is at most epsilon with probability 1 - delta.
* **Executor** (`forge/model.py`). Loads Hugging Face weights (Llama, Mistral, Qwen2, Qwen3
  families) and runs Forge's own forward pass over the packed batch. Tests check its logits and
  greedy tokens against `transformers` for Llama (default and Llama-3 RoPE scaling), Mistral, Qwen2 and Qwen3.
* **One process.** Model compute runs on the main thread and HTTP on a second one. (Running the
  model on a second thread made each decode step 58 → 75 ms: PyTorch's CPU pool of the first
  thread kept spinning.)

### What came from where

| Part | Source |
|---|---|
| Packed-batch forward over a paged KV cache, block gather, executor, request state | Pacer `pacer/model.py`, `pacer/engine.py`, generalised to load Hugging Face weights |
| Scheduler (decode-first, chunked prefill, KV-aware admission, budget search) | Pacer `pacer/scheduler.py` |
| C++17 core: block allocator, budget planner, Moore-Hodgson, online conformal | Pacer `pacer/csrc/core.cpp` (PR #1), unchanged logic |
| Latency features, profiler, conformal margin | Pacer `pacer/costmodel.py`, `pacer/profiler.py` |
| Router scorer, Ladder, Learn-then-Test | Thrift `thrift_llm/router.py`, `thrift_llm/risk.py` |
| New in Forge | HF weight loading and RoPE variants, OpenAI API and streaming, SLO controller logic around Pacer's parts (admission, honest status), metrics, single-thread engine loop, naive baseline, benchmarks, tests |

## Reproduce

```bash
python -m pytest -q                                          # 50 tests: unit + a real server integration test
python -m benchmarks.make_shape_model                        # Qwen2.5-0.5B-shaped model (random weights)
python -m benchmarks.bench throughput --model models/qwen2.5-0.5b-shape    # tables 1-4  (~25 min)
python -m benchmarks.bench slo --model models/qwen2.5-0.5b-shape           # table 5    (~35 min)
python -m benchmarks.train_models --out models               # forge-s and forge-l (already in the repo; ~1 h)
python -m benchmarks.router --small models/forge-s --large models/forge-l  # train + certify the router
python -m benchmarks.bench router --small models/forge-s --large models/forge-l --router results/router_policy.json
python -m benchmarks.report                                  # print every table from results/
```

Server logs from each benchmark run go to `results/logs/` (not committed).

## What is real and what is not

* Real: every number above was measured by the scripts in this repo on the machine described.
  The integration test starts the real server and gets a real streamed answer from a real trained
  model (`forge-s` reverses "planet" to "tenalp").
* Not measured: GPUs (none available), the real Qwen2.5-0.5B weights (blocked download; same
  architecture used instead), vLLM (not installed). Nothing here is projected from those.
* Not yet run: serving a downloaded Hugging Face checkpoint end to end (the Quick start command).
  The loader and forward pass are tested against `transformers` on randomly initialised Llama,
  Mistral, Qwen2 and Qwen3 models, which is the same code path.
* `models/forge-s` (0.44M parameters) and `models/forge-l` (3.2M) are tiny models trained here
  on exact-match tasks so the router has two models with measurable quality to choose between.

## Limits and next steps

* CPU only. The next measurement is a GPU run (the executor already takes `--device cuda`, but it
  has not been run on one).
* Under overload the controller protects per-token latency and TTFT pays; a TTFT-aware admission
  policy (and Pacer's slack banking) is the next step.
* One process, one device; no tensor parallelism, no prefix caching, no quantisation.
* Not built on purpose: auth, UI, database.

## License

MIT. Built with AI-assisted development (Claude Code).
