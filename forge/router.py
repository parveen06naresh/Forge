"""Router: send each request to the cheapest model that answers it well enough.

Taken from Thrift (github.com/parveen06naresh/thrift, thrift_llm/router.py), Parveen's
LLM cost gateway, where it was evaluated on HELM. One logistic scorer per cheaper model
estimates P(that model answers as well as the strongest one) from hashed n-grams and
structural features of the prompt. A request goes to the cheapest model whose score clears
a threshold t, else to the strongest model.

The threshold is never hand-tuned. `Ladder.calibrate` runs Learn-then-Test (forge/risk.py)
on held-out prompts with known per-model quality, so that

    E[ quality(strongest) - quality(routed) ]  <=  epsilon     with probability >= 1 - delta.

In Forge the tiers are local models served by this process, and "cheaper" means fewer
measured CPU-seconds per token.
"""
from __future__ import annotations

import base64
import json
import math
import re
import zlib
from dataclasses import dataclass, field

import numpy as np

from . import risk

WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOP = frozenset(
    """a an the of to in on for and or but is are was were be been being am do does did done have has had
    i me my we our you your he she it its they them their this that these those there here what which who whom
    whose when where why how can could would should will shall may might must at by from with about as into
    than then so if not no yes up out over under again very just also any all some most more such only own
    same too s t don doesn didn isn aren wasn weren won wouldn shouldn couldn get got best way much many""".split()
)


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def targets(q_cheap, q_strong) -> np.ndarray:
    """Soft label: 1 - (how much quality the cheap model gives up), clipped to [0, 1]."""
    return 1.0 - np.clip(np.asarray(q_strong) - np.asarray(q_cheap), 0.0, 1.0)


DIM = 1 << 13
_MATH = re.compile(r"[=+\-*/^√∑∫≤≥<>]|\\frac|\\sqrt|\$")
_CODE = re.compile(r"```|def |class |function |;\s*$|\{|\}|import ", re.M)
_CHOICE = re.compile(r"(?m)^\s*(?:\(?[A-Ea-e][).:])\s")
_HARD = re.compile(r"\b(prove|derive|why|explain|step by step|calculate|compute|how many|probability|integral"
                   r"|optimi[sz]e|algorithm)\b", re.I)

DENSE = ["bias", "log_chars", "log_words", "digit_frac", "math_syms", "code", "choices", "questions", "hard_words", "newlines"]


def featurize(text: str) -> dict[int, float]:
    """Sparse feature dict: dense structural features in [0, len(DENSE)), hashed n-grams after."""
    t = text[-6000:]  # the end of a prompt (the actual question) carries most of the signal
    ws = words(t)
    n = max(1, len(ws))
    f = {
        0: 1.0,
        1: math.log1p(len(text)) / 10,
        2: math.log1p(len(ws)) / 8,
        3: sum(c.isdigit() for c in t) / max(1, len(t)) * 10,
        4: min(1.0, len(_MATH.findall(t)) / 20),
        5: min(1.0, len(_CODE.findall(t)) / 5),
        6: min(1.0, len(_CHOICE.findall(t)) / 4),
        7: min(1.0, t.count("?") / 3),
        8: min(1.0, len(_HARD.findall(t)) / 3),
        9: min(1.0, t.count("\n") / 50),
    }
    off = len(DENSE)
    span = DIM - off
    scale = 1.0 / math.sqrt(n)
    for i, w in enumerate(ws):
        if w in STOP:
            continue
        k = off + zlib.crc32(b"u" + w.encode()) % span
        f[k] = f.get(k, 0.0) + scale
        if i + 1 < len(ws):
            k = off + zlib.crc32(b"b" + (w + " " + ws[i + 1]).encode()) % span
            f[k] = f.get(k, 0.0) + 0.5 * scale
    return f


def _dense(rows: list[dict[int, float]]) -> np.ndarray:
    X = np.zeros((len(rows), DIM), dtype=np.float32)
    for r, f in enumerate(rows):
        for k, v in f.items():
            X[r, k] = v
    return X


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _fit_w(feats: list[dict[int, float]], y, l2: float = 1e-4, epochs: int = 40, lr: float = 0.05, seed: int = 0) -> np.ndarray:
    """Logistic regression with soft labels, mini-batch Adam."""
    y = np.asarray(y, dtype=np.float32)
    rng = np.random.default_rng(seed)
    w = np.zeros(DIM, dtype=np.float32)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    step = 0
    bs = 256
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for b in range(0, len(y), bs):
            idx = order[b : b + bs]
            X = _dense([feats[i] for i in idx])
            g = X.T @ (_sigmoid(X @ w) - y[idx]) / len(idx) + l2 * w
            step += 1
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            w -= lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return w


def _pack(w: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(w.astype(np.float16).tobytes(), 9)).decode()


def _unpack(s: str) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b64decode(s)), dtype=np.float16).astype(np.float32)


@dataclass
class Ladder:
    """N-model router across providers, ordered cheapest -> strongest (the reference model).

    One scorer per cheaper model k estimates P(model k answers as well as the strongest). A
    request goes to the cheapest model whose score clears the threshold t, else to the
    strongest. The single knob t is certified exactly like the two-tier router:

        E[ quality(strongest) - quality(chosen) ]  <=  epsilon     with probability >= 1 - delta
    """

    models: list = field(default_factory=list)  # tier names, cheapest first, strongest last
    W: np.ndarray = field(default_factory=lambda: np.zeros((DIM, 0), dtype=np.float32))
    threshold: float = 1.01
    certificate: dict | None = None
    meta: dict = field(default_factory=dict)

    @property
    def tiers(self) -> list[str]:
        return list(self.models)

    def fit(self, texts: list[str], Q, **kw) -> Ladder:
        """Q: (n, K) per-prompt quality of each model, columns in `models` order."""
        Q = np.asarray(Q, dtype=np.float64)
        feats = [featurize(t) for t in texts]
        cols = [_fit_w(feats, targets(Q[:, k], Q[:, -1]), **kw) for k in range(Q.shape[1] - 1)]
        self.W = np.stack(cols, axis=1)
        return self

    def scores(self, texts: list[str]) -> np.ndarray:
        out = np.empty((len(texts), self.W.shape[1]))
        for b in range(0, len(texts), 512):
            out[b : b + 512] = _sigmoid(_dense([featurize(t) for t in texts[b : b + 512]]) @ self.W)
        return out

    @staticmethod
    def choose(S: np.ndarray, t: float) -> np.ndarray:
        """Index of the cheapest model whose score >= t; the strongest (K-1) if none."""
        ok = np.asarray(S) >= t
        first = np.argmax(ok, axis=1)
        return np.where(ok.any(axis=1), first, S.shape[1])

    def calibrate(self, texts: list[str], Q, epsilon: float = 0.02, delta: float = 0.1) -> risk.Certificate:
        cert = calibrate_ladder(self.scores(texts), Q, epsilon, delta)
        self.threshold = cert.setting
        self.certificate = cert.to_dict()
        return cert

    def route(self, text: str) -> tuple[str, float]:
        f = featurize(text)
        idx = np.fromiter(f.keys(), dtype=np.int64)
        val = np.fromiter(f.values(), dtype=np.float32)
        s = _sigmoid(val @ self.W[idx])
        k = int(self.choose(s[None, :], self.threshold)[0])
        return self.models[k], float(s.max()) if len(s) else 0.0

    def to_dict(self) -> dict:
        return {"format": "thrift-ladder-v1", "models": self.models, "threshold": self.threshold, "certificate": self.certificate,
                "meta": self.meta, "dim": DIM, "W": [_pack(self.W[:, k]) for k in range(self.W.shape[1])]}

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path: str) -> Ladder:
        with open(path) as f:
            d = json.load(f)
        if d.get("format") != "thrift-ladder-v1" or d.get("dim") != DIM:
            raise ValueError(f"{path}: not a thrift-ladder-v1 file with dim {DIM}")
        W = np.stack([_unpack(c) for c in d["W"]], axis=1)
        return cls(d["models"], W, d["threshold"], d.get("certificate"), d.get("meta", {}))


def calibrate_ladder(S, Q, epsilon: float, delta: float) -> risk.Certificate:
    """Learn-then-Test over the ladder threshold, strictest (everything to the strongest) first."""
    S = np.asarray(S, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    ref = Q[:, -1]
    qs = np.unique(np.quantile(S, np.linspace(1, 0, 201)))[::-1]
    grid = [1.01] + [float(x) for x in qs]
    rows = np.arange(len(S))

    def loss(t):
        return np.clip(ref - Q[rows, Ladder.choose(S, t)], 0, 1)

    return risk.learn_then_test(grid, loss, epsilon, delta)


def load_policy(path: str) -> Ladder:
    return Ladder.load(path)
