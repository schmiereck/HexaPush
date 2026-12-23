"""Slots <-> matrix: every slot is a vector with n values, one shared space per slot type (class, color, ...).

_ is the zero vector, every word has length 1. The start vectors are only well spread and carry no meaning; training
replaces them. They belong to the trained network and must be stored together with its weights.
"""

from __future__ import annotations

import math
import random

from .grammar import COMMAND, measure_m, slots, words

DISTANCE_M = {"contact": 0.0, "near": 0.10}


class Codebook:
    def __init__(self, profile: str = "table", n: int = 8, seed: int = 0):
        self.n, self._rng = int(n), random.Random(seed)
        self.space: dict[str, dict[str, list[float]]] = {}
        for typ, ws in words(profile).items():
            self.space[typ] = {}
            for w in ws + ["?"]:
                self.add(typ, w, self.distance(DISTANCE_M[w]) if typ == "distance" and w in DISTANCE_M else None)

    def add(self, typ: str, word: str, vector: list[float] | None = None) -> None:
        """New word; all existing vectors and the input size stay the same."""
        space = self.space[typ]
        if word in space:
            raise ValueError(f"{typ} already knows '{word}'")
        if vector is None:          # of 300 random directions the one farthest from all others
            cand = [_unit([self._rng.gauss(0, 1) for _ in range(self.n)]) for _ in range(300)]
            vector = min(cand, key=lambda k: max((_dot(k, v) for v in space.values()), default=0.0))
        if len(vector) != self.n:
            raise ValueError(f"vector needs {self.n} values")
        space[word] = _unit(vector)

    def vocabulary(self) -> dict[str, list[str]]:
        """Word lists for grammar.parse, including added words."""
        return {t: [w for w in s if w != "?"] for t, s in self.space.items()}

    def distance(self, meters: float, maximum: float = 3.0) -> list[float]:
        """Words and measures share one continuous scale."""
        pos = math.log1p(meters / 0.05) / math.log1p(maximum / 0.05) * (self.n - 1)
        return _unit([math.exp(-((pos - i) ** 2) / 2) for i in range(self.n)])

    def vector(self, typ: str, word: str) -> list[float]:
        if word == "_":
            return [0.0] * self.n
        if typ == "distance" and (m := measure_m(word)) is not None:
            return self.distance(m)
        return list(self.space[typ][word])

    def encode(self, values: dict[str, str]) -> list[list[float]]:
        return [self.vector(p.split(".")[-1], w) for p, w in values.items()]

    def decode(self, matrix, block=COMMAND, any_below: float = 0.5) -> dict[str, str]:
        """Most similar word per slot; short vectors mean _. A measure comes back as the closest distance word."""
        out = {}
        for p, v in zip(slots(block), matrix, strict=True):
            space = self.space[p.split(".")[-1]]
            out[p] = "_" if math.hypot(*v) < any_below else max(space, key=lambda w: _dot(space[w], v))
        return out


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def _unit(v) -> list[float]:
    n = math.hypot(*v)
    return [x / n for x in v]
