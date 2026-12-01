"""Bradley-Terry / win-count ranking from sparse comparison graphs."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def win_count(n: int, edges: Sequence[Tuple[int, int]], outcomes: Sequence[float],
              weights: Sequence[float]) -> np.ndarray:
    s = np.zeros(n)
    for (i, j), y, w in zip(edges, outcomes, weights):
        if y > 0.5:
            s[i] += w
        elif y < 0.5:
            s[j] += w
        else:
            s[i] += 0.5 * w
            s[j] += 0.5 * w
    return s


def fit_bt(n: int, edges: Sequence[Tuple[int, int]], outcomes: Sequence[float],
           weights: Sequence[float], anchor: np.ndarray, mu: float = 1.0,
           lr: float = 0.1, epochs: int = 500, l2: float = 1e-4) -> np.ndarray:
    s = anchor.astype(float).copy()
    for _ in range(epochs):
        g = -mu * (s - anchor) - l2 * s
        for (i, j), y, w in zip(edges, outcomes, weights):
            p = 1.0 / (1.0 + np.exp(-np.clip(s[i] - s[j], -30, 30)))
            d = w * (y - p)
            g[i] += d
            g[j] -= d
        s += lr * g
    return s


def edge_arrays(w: "pd.DataFrame") -> Tuple[List[Tuple[int, int]], List[float], List[float]]:
    edges, outcomes, weights = [], [], []
    for _, r in w.iterrows():
        edges.append((int(r.i), int(r.j)))
        if r.physical_winner == "tie":
            outcomes.append(0.5); weights.append(0.3)
        elif r.physical_winner == "uncertain":
            outcomes.append(0.5); weights.append(0.0)
        else:
            outcomes.append(1.0 if r.physical_winner == "A" else 0.0); weights.append(1.0)
    return edges, outcomes, weights
