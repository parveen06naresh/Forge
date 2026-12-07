"""Continuous batching, chunked prefill and admission, with the SLO controller off and on."""
import numpy as np

from forge.kv_cache import PagedKVCache
from forge.request import Request, SamplingParams
from forge.scheduler import Scheduler
from forge.slo import LatencyModel, SLOController

# 1 ms per step + 1 ms per token: easy to reason about.
COEF = np.array([1e-3, 1e-3, 0, 0, 0, 0, 0])


def make(enabled=False, blocks=64, block_size=4, max_num_seqs=8, max_step_tokens=32, tpot=1.0):
    cache = PagedKVCache(1, 1, 2, blocks, block_size)
    slo = SLOController(LatencyModel(COEF), tpot_limit=tpot, ttft_limit=10.0, enabled=enabled)
    return Scheduler(cache, slo, max_num_seqs, max_step_tokens), cache


def req(rid, prompt, out=4, arrival=0.0):
    return Request(rid, list(range(prompt)), SamplingParams(max_tokens=out), arrival=arrival)


def step(batch):
    """Pretend the executor ran: advance prefill, give each finished prompt / decode a token."""
    for r, n in batch:
        if r.in_prefill:
            r.num_prefilled += n
            if r.in_prefill:
                continue
        r.output_ids.append(1)


def test_long_prompt_is_chunked_to_the_step_budget():
    s, _ = make(max_step_tokens=32)
    waiting, running = [req(0, 100)], []
    sizes = []
    while waiting or any(r.in_prefill for r in running):
        b = s.schedule(0.0, waiting, running)
        sizes.append(sum(n for _, n in b))
        step(b)
    assert sizes == [32, 32, 32, 4]


def test_decodes_always_run_and_prefill_fills_the_rest():
    s, _ = make(max_step_tokens=16)
    running = []
    waiting = [req(0, 3)]
    step(s.schedule(0.0, waiting, running))          # request 0 prefilled, now decoding
    waiting.append(req(1, 40))
    b = s.schedule(0.0, waiting, running)
    assert (running[0], 1) in b                      # the decode was not stalled by the new prompt
    assert sum(n for _, n in b) == 16                # 1 decode + 15 prompt tokens
    assert [r.rid for r in running] == [0, 1]        # request 1 joined mid-flight (continuous batching)


def test_admission_waits_for_kv_memory_and_reuses_freed_blocks():
    s, cache = make(blocks=6, block_size=4)          # 24 slots
    a, b = req(0, 8, out=4), req(1, 8, out=4)        # 3 blocks each
    c = req(2, 8, out=4)
    waiting, running = [a, b, c], []
    s.schedule(0.0, waiting, running)
    assert running == [a, b] and waiting == [c]      # c does not fit yet
    cache.free(a.blocks)                             # a finishes
    running.remove(a)
    s.schedule(0.0, waiting, running)
    assert c in running and cache.num_free == 0


def test_fcfs_head_of_line_is_kept():
    s, _ = make(blocks=4, block_size=4)
    big, small = req(0, 14, out=2), req(1, 2, out=2)  # big needs 4 blocks, small 1
    waiting, running = [req(9, 2, out=2), big, small], []
    s.schedule(0.0, waiting, running)
    assert [r.rid for r in running] == [9] and waiting == [big, small]  # small does not jump the blocked big one


def test_max_num_seqs_caps_the_batch():
    s, _ = make(max_num_seqs=2)
    waiting, running = [req(i, 2) for i in range(5)], []
    s.schedule(0.0, waiting, running)
    assert len(running) == 2 and len(waiting) == 3


def test_controller_shrinks_prefill_to_hold_the_tpot_limit():
    # Limit 10.5 ms: 1 ms fixed + 1 ms/token leaves room for 9 tokens per step.
    s, _ = make(enabled=True, max_step_tokens=64, tpot=0.0105)
    waiting, running = [req(0, 3)], []
    step(s.schedule(0.0, waiting, running))
    waiting.append(req(1, 50))
    b = s.schedule(0.0, waiting, running)
    assert sum(n for _, n in b) == 9                 # 1 decode + 8 prompt tokens, not 64
    off, _ = make(enabled=False, max_step_tokens=64, tpot=0.010)
    waiting, running = [req(0, 3)], []
    step(off.schedule(0.0, waiting, running))
    waiting.append(req(1, 50))
    assert sum(n for _, n in off.schedule(0.0, waiting, running)) == 51  # controller off: whole prompt


def test_controller_holds_admission_when_decodes_would_break_the_limit():
    # Limit 5 ms: a decode step over k sequences costs (1 + k) ms, so at most 4 may decode.
    s, _ = make(enabled=True, max_num_seqs=16, tpot=0.005)
    waiting, running = [req(i, 1, out=50) for i in range(8)], []
    for _ in range(4):
        step(s.schedule(0.0, waiting, running))
    assert len(running) == 4 and len(waiting) == 4


def test_controller_always_makes_progress_on_an_idle_engine():
    s, _ = make(enabled=True, max_step_tokens=64, tpot=1e-6)  # impossible limit
    waiting, running = [req(0, 20)], []
    b = s.schedule(0.0, waiting, running)
    assert b and sum(n for _, n in b) == 20
