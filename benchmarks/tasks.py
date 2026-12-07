"""Exact-match tasks used to train the two local models and to measure routing quality.

Hugging Face downloads are blocked in the environment these benchmarks were run in, so
Forge ships two small models trained here from scratch. Their quality is measured on
these tasks with exact-match scoring: every quality number in results/ is a fraction of
answers that were exactly right, never a judgement call.

Four task families, each with an easy-to-hard difficulty knob:
  add       "What is 482 + 37?"                -> "519"          (1-4 digit operands)
  sub       "What is 905 - 388?"               -> "517"          (1-4 digit operands)
  reverse   "Reverse the word: planet"          -> "tenalp"       (3-9 letters)
  sort      "Sort these digits: 7 2 9 4"        -> "2 4 7 9"      (3-9 digits)
"""
from __future__ import annotations

import random
import string

FAMILIES = ("add", "sub", "reverse", "sort")
LEVELS = {"add": (1, 4), "sub": (1, 4), "reverse": (3, 9), "sort": (3, 9)}


def _num(rng: random.Random, digits: int) -> int:
    return rng.randint(0 if digits == 1 else 10 ** (digits - 1), 10 ** digits - 1)


def make(family: str, level: int, rng: random.Random) -> tuple[str, str]:
    """One (prompt, answer) pair of the given family at the given difficulty level."""
    if family == "add":
        a, b = _num(rng, level), _num(rng, rng.randint(1, level))
        if rng.random() < 0.5:
            a, b = b, a
        return f"What is {a} + {b}?", str(a + b)
    if family == "sub":
        a, b = _num(rng, level), _num(rng, rng.randint(1, level))
        a, b = max(a, b), min(a, b)
        return f"What is {a} - {b}?", str(a - b)
    if family == "reverse":
        w = "".join(rng.choice(string.ascii_lowercase) for _ in range(level))
        return f"Reverse the word: {w}", w[::-1]
    if family == "sort":
        d = [str(rng.randint(0, 9)) for _ in range(level)]
        return f"Sort these digits: {' '.join(d)}", " ".join(sorted(d))
    raise ValueError(f"unknown task family {family!r}")


def sample(rng: random.Random) -> tuple[str, str, str, int]:
    """A random task: (prompt, answer, family, level), uniform over families and levels."""
    fam = rng.choice(FAMILIES)
    lo, hi = LEVELS[fam]
    level = rng.randint(lo, hi)
    p, a = make(fam, level, rng)
    return p, a, fam, level


def dataset(n: int, seed: int) -> list[tuple[str, str, str, int]]:
    rng = random.Random(seed)
    return [sample(rng) for _ in range(n)]
