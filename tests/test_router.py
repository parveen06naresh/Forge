"""Thrift's router inside Forge: learns who is good enough, and its quality guarantee holds."""
import numpy as np

from forge import risk
from forge.router import Ladder, load_policy


def synthetic(n, seed):
    """Short prompts: both models right. Long prompts: only the large model is right."""
    rng = np.random.default_rng(seed)
    texts, Q = [], []
    for _ in range(n):
        hard = rng.random() < 0.4
        k = int(rng.integers(6, 9)) if hard else int(rng.integers(1, 3))
        texts.append("What is " + " + ".join(str(int(rng.integers(10 ** (k - 1), 10 ** k))) for _ in range(2)) + "?")
        large_ok = rng.random() < 0.95
        small_ok = (rng.random() < 0.2) if hard else large_ok
        Q.append([float(small_ok), float(large_ok)])
    return texts, np.array(Q)


def test_routes_easy_to_small_hard_to_large_within_epsilon():
    tr, Qtr = synthetic(1500, 0)
    ca, Qca = synthetic(1500, 1)
    te, Qte = synthetic(3000, 2)
    lad = Ladder(models=["small", "large"]).fit(tr, Qtr)
    cert = lad.calibrate(ca, Qca, epsilon=0.02, delta=0.1)
    assert cert.index >= 0 and cert.risk_ucb >= cert.empirical_risk
    pick = Ladder.choose(lad.scores(te), lad.threshold)
    loss = np.clip(Qte[:, 1] - Qte[np.arange(len(te)), pick], 0, 1).mean()
    assert loss <= 0.02                       # the certified bound holds on fresh traffic
    assert 0.4 < np.mean(pick == 0) < 0.7     # and most easy prompts go to the small model
    assert lad.route("What is 3 + 4?")[0] == "small"
    assert lad.route("What is 48213907 + 77312094?")[0] == "large"


def test_useless_small_model_gets_at_most_epsilon_of_traffic():
    tr, Qtr = synthetic(800, 3)
    ca, Qca = synthetic(1500, 5)
    Qtr[:, 0] = Qca[:, 0] = 0.0               # the small model is always wrong
    Qtr[:, 1] = Qca[:, 1] = 1.0               # and the large one always right
    lad = Ladder(models=["small", "large"]).fit(tr, Qtr)
    lad.calibrate(ca, Qca, epsilon=0.02, delta=0.1)
    share = np.mean(Ladder.choose(lad.scores(ca), lad.threshold) == 0)
    assert share <= 0.02                      # every prompt sent to it costs a full point


def test_policy_round_trips_through_json(tmp_path):
    tr, Q = synthetic(500, 4)
    lad = Ladder(models=["small", "large"]).fit(tr, Q)
    lad.calibrate(tr, Q, epsilon=0.05, delta=0.1)
    lad.save(tmp_path / "p.json")
    back = load_policy(str(tmp_path / "p.json"))
    assert back.models == lad.models and back.threshold == lad.threshold
    assert [back.route(t)[0] for t in tr[:40]] == [lad.route(t)[0] for t in tr[:40]]


def test_learn_then_test_stops_at_the_first_unsafe_setting():
    losses = {0.0: np.zeros(1000), 1.0: np.r_[np.ones(10), np.zeros(990)], 2.0: np.r_[np.ones(200), np.zeros(800)]}
    cert = risk.learn_then_test([0.0, 1.0, 2.0], lambda s: losses[s], epsilon=0.05, delta=0.1)
    assert cert.setting == 1.0 and cert.index == 1 and cert.risk_ucb < 0.05
