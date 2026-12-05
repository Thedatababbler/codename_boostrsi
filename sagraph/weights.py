"""Weights (design doc 2.3; R2b).

Across tasks: w_i = 1 / (0.1 + p_i), p_i = success rate or normalised score of the current graph on task i; capped
at 5x the mean; normalised to sum 1.

Within one task (symptom categories): w_c = f_c * 2^m_c. f_c = share of the latest window showing c. m_c = number of
earlier rounds in which a branch aimed at c was tried and f_c did not fall by at least 30% from that round's window to
the next round's window (f_next > 0.7 * f_then; rounds with f_then = 0 do not count), capped at 3.
"""
from __future__ import annotations

import statistics as st

EPS, CAP = 0.1, 5.0
FALL, M_CAP = 0.30, 3


def task_weights(p: dict) -> dict:
    w = {k: 1.0 / (EPS + max(0.0, v)) for k, v in p.items()}
    m = st.fmean(w.values())
    w = {k: min(v, CAP * m) for k, v in w.items()}
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


class SymptomTracker:
    def __init__(self, categories):
        self.categories = list(categories)
        self.windows: list[dict] = []          # f per round (the diagnosis window of that round)
        self.targeted: list[set] = []          # categories targeted by the candidates tried in that round

    def add_category(self, c):
        if c not in self.categories:
            self.categories.append(c)

    def observe(self, shares: dict):
        """Called at the start of a round with the shares of its diagnosis window."""
        self.windows.append({c: float(shares.get(c, 0.0)) for c in self.categories})
        self.targeted.append(set())

    def mark_targeted(self, cats):
        self.targeted[-1] |= set(cats)

    def m(self, c) -> int:
        k = 0
        for r in range(len(self.windows) - 1):
            if c in self.targeted[r]:
                f0, f1 = self.windows[r].get(c, 0.0), self.windows[r + 1].get(c, 0.0)
                if f0 > 0 and f1 > (1 - FALL) * f0:
                    k += 1
        return min(k, M_CAP)

    def weights(self) -> dict:
        f = self.windows[-1]
        return {c: f.get(c, 0.0) * 2 ** self.m(c) for c in self.categories}

    def table(self) -> list[dict]:
        f, w = self.windows[-1], self.weights()
        return sorted(({"category": c, "share": f.get(c, 0.0), "unresolved_rounds": self.m(c), "weight": w[c]}
                       for c in self.categories), key=lambda r: (-r["weight"], -r["share"], r["category"]))


def weighted_rate(shares: dict, weights: dict) -> float:
    """Weighted symptom rate of an arm: sum over categories of weight * share (lower is better)."""
    return sum(weights.get(c, 0.0) * s for c, s in shares.items())
