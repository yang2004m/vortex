"""Decomposition helpers: common / specific energy and task-value statistics."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .statistics import normalize, projection_energy


def decompose(X: np.ndarray, Uc: np.ndarray):
    """Return (common, residual) parts of every row."""
    X = normalize(X)
    C = (X @ Uc) @ Uc.T
    return C, X - C


def energy_ratio(X: np.ndarray, Uc: np.ndarray) -> Dict[str, float]:
    e = projection_energy(X, Uc)
    return {"mean": round(float(e.mean()), 4), "median": round(float(np.median(e)), 4),
            "p10": round(float(np.percentile(e, 10)), 4),
            "p90": round(float(np.percentile(e, 90)), 4)}


def class_centroid_stats(X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    X = normalize(X)
    p, n = X[y == 1].mean(0), X[y == 0].mean(0)
    p, n = p / max(np.linalg.norm(p), 1e-12), n / max(np.linalg.norm(n), 1e-12)
    return {"pos_neg_centroid_cosine": round(float(p @ n), 4),
            "between_centroid_distance": round(float(np.linalg.norm(p - n)), 4),
            "mean_pos_radius": round(float(np.mean(np.linalg.norm(X[y == 1] - p, axis=1))), 4),
            "mean_neg_radius": round(float(np.mean(np.linalg.norm(X[y == 0] - n, axis=1))), 4)}


def morphology_separability(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Fraction of nearest-neighbour pairs sharing the (weak) morphology family."""
    from .statistics import normalize

    X = normalize(X)
    G = X @ X.T
    np.fill_diagonal(G, -np.inf)
    nn = np.argmax(G, axis=1)
    same = float(np.mean(labels[nn] == labels))
    fam = {}
    for lab in sorted(set(labels)):
        idx = np.where(labels == lab)[0]
        if len(idx) < 2:
            continue
        sub = G[np.ix_(idx, idx)]
        np.fill_diagonal(sub, -np.inf)
        fam[str(lab)] = round(float(np.mean(labels[np.argmax(sub, axis=1)] == lab)), 4)
    return {"knn1_same_family": round(same, 4), "per_family": fam}
