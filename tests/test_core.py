"""The C++17 hot path: block allocator, budget planner, Moore-Hodgson, online conformal."""
import itertools
import random

import numpy as np
import pytest

from forge._ext import core
from forge.slo import featurize


def test_allocator_hands_out_and_reclaims_blocks():
    a = core.BlockAllocator(8, 4)
    assert a.blocks_needed(1) == 1 and a.blocks_needed(4) == 1 and a.blocks_needed(5) == 2
    x = a.admit(9)  # 3 blocks
    assert len(x) == 3 and a.num_free == 5
    y = a.admit(20)  # 5 blocks
    assert a.num_free == 0 and not a.can_admit(1)
    assert set(x).isdisjoint(y) and sorted(x + y) == list(range(8))
    with pytest.raises(RuntimeError, match="out of KV blocks"):
        a.admit(1)
    a.release(x)
    assert a.num_free == 3 and a.can_admit(12) and not a.can_admit(13)
    assert sorted(a.admit(12)) == sorted(x)  # freed blocks are reused


def test_slots_follow_the_block_table():
    a = core.BlockAllocator(10, 4)
    table = [7, 2, 5]
    assert a.slots(table, 0, 12) == [28, 29, 30, 31, 8, 9, 10, 11, 20, 21, 22, 23]
    assert a.slots(table, 5, 7) == [9, 10]
    with pytest.raises(ValueError):
        core.BlockAllocator(0, 4)


def predict(coef, remaining, prefilled, dec, budget):
    pre, left = [], budget
    for r, p in zip(remaining, prefilled):
        if left <= 0:
            break
        n = min(r, left)
        pre.append((n, p + n))
        left -= n
    return float(featurize(pre, dec) @ coef)


def test_budget_planner_returns_the_largest_budget_that_fits():
    rng = np.random.default_rng(0)
    for _ in range(200):
        coef = rng.uniform(0, 1e-3, 7)
        k = int(rng.integers(0, 5))
        remaining = rng.integers(1, 300, k).tolist()
        prefilled = rng.integers(0, 500, k).tolist()
        dec = rng.integers(1, 800, int(rng.integers(0, 20))).tolist()
        hi = sum(remaining)
        target = float(rng.uniform(0, predict(coef, remaining, prefilled, dec, hi) * 1.2))
        c = core.BudgetPlanner(coef.tolist()).plan(remaining, prefilled, dec, target, hi)
        ok = [b for b in range(hi + 1) if predict(coef, remaining, prefilled, dec, b) <= target]
        assert c == (max(ok) if ok else 0)


def test_budget_planner_without_decodes_uses_everything():
    assert core.BudgetPlanner([1.0] * 7).plan([10, 20], [0, 0], [], float("inf"), 30) == 30


def misses(order, arrival, cost, now, ttft):
    t, m = 0.0, 0
    for i in order:
        t += cost[i]
        m += now + t > arrival[i] + ttft
    return m


def test_moore_hodgson_minimises_deadline_misses():
    rng = random.Random(0)
    for _ in range(150):
        n = rng.randint(1, 7)
        arrival = [rng.uniform(0, 3) for _ in range(n)]
        cost = [rng.uniform(0.1, 2) for _ in range(n)]
        order = core.moore_hodgson(arrival, cost, list(range(n)), 1.0, 2.0)
        assert sorted(order) == list(range(n))
        best = min(misses(p, arrival, cost, 1.0, 2.0) for p in itertools.permutations(range(n)))
        assert misses(order, arrival, cost, 1.0, 2.0) == best


def test_online_conformal_tracks_its_target_rate_under_drift():
    rng = np.random.default_rng(1)
    c = core.OnlineConformal(0.05, 0.01, 256, 32)
    assert not c.ready
    for t in range(6000):
        scale = 1.0 if t < 3000 else 1.6  # the hardware gets 60% slower halfway through
        c.update(float(scale * rng.lognormal(0, 0.2)))
    assert c.ready
    assert abs(c.misses / c.n - 0.05) < 0.015
    assert c.bound() > 1.6  # the bound moved up with the drift
