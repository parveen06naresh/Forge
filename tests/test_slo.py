"""Latency model fit, conformal re-calibration and honest SLO status."""
import numpy as np

from forge.slo import LatencyModel, SLOController, featurize


def test_latency_model_recovers_true_coefficients():
    rng = np.random.default_rng(0)
    true = np.array([2e-3, 5e-5, 1e-8, 2e-7, 0, 1e-4, 3e-5])
    X = np.stack([featurize([(int(n), int(n + d))] if n else [], rng.integers(1, 500, int(k)).tolist())
                  for n, d, k in zip(rng.integers(0, 400, 300), rng.integers(0, 300, 300), rng.integers(0, 32, 300))])
    y = X @ true * rng.lognormal(0, 0.01, len(X))
    m = LatencyModel.fit(X, y)
    pred = X @ m.coef
    assert np.mean(np.abs(pred - y) / y) < 0.02


def test_controller_tightens_its_target_when_hardware_slows_down():
    c = SLOController(LatencyModel(np.array([0.01, 0, 0, 0, 0, 0, 0])), tpot_limit=0.1, ttft_limit=1.0)
    assert c.target() == 0.1
    for _ in range(300):
        c.observe([], [10], 0.01)        # as predicted
    calm = c.target()
    for _ in range(600):
        c.observe([], [10], 0.02)        # now every step takes twice as long
    assert c.target() < calm * 0.6
    assert c.can_admit([10]) is (0.01 <= c.target())


def test_status_says_holding_then_violated_with_a_reason():
    c = SLOController(LatencyModel(np.array([0.01, 0, 0, 0, 0, 0, 0])), tpot_limit=0.05, ttft_limit=1.0)
    for _ in range(50):
        c.observe([], [10], 0.01)
        c.record_request(0.2, 0.01)
    c.update_state(queued=0)
    st = c.status()
    assert st["state"] == "holding" and st["requests_within_slo"] == 1.0
    for _ in range(100):
        c.observe([], [10], 0.08)        # steps now take 80 ms > 50 ms limit
    c.update_state(queued=7)
    st = c.status()
    assert st["state"] == "violated"
    assert "p99 per-token latency" in st["reason"] and "limit 50 ms" in st["reason"]


def test_status_blames_the_machine_when_even_batch_one_is_too_slow():
    c = SLOController(LatencyModel(np.array([0.2, 0, 0, 0, 0, 0, 0])), tpot_limit=0.05, ttft_limit=1.0)
    for _ in range(40):
        c.observe([], [10], 0.2)
    c.update_state(queued=0)
    assert "cannot meet the TPOT limit even at batch size 1" in c.status()["reason"]


def test_request_accounting():
    c = SLOController(LatencyModel(np.zeros(7) + 1e-3), tpot_limit=0.1, ttft_limit=1.0)
    assert c.record_request(0.5, 0.05) is True
    assert c.record_request(1.5, 0.05) is False   # TTFT too slow
    assert c.record_request(0.5, 0.2) is False    # TPOT too slow
    assert c.record_request(None, None) is False  # never produced a token
