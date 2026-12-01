"""Paired statistics for HVRG (cluster bootstrap by date_group)."""
from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np


def cluster_bootstrap(values: np.ndarray, groups: np.ndarray, n_boot: int = 2000,
                      seed: int = 0) -> Dict[str, float]:
    v = np.asarray(values, float)
    g = np.asarray(groups)
    uniq = np.unique(g)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(g == u)[0] for u in pick])
        means[b] = v[idx].mean()
    return {"mean": float(v.mean()), "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5))}


def paired_delta(a: Iterable[float], b: Iterable[float]) -> Dict[str, float]:
    x = np.asarray(list(a), float)
    y = np.asarray(list(b), float)
    d = x - y
    return {"n": int(len(d)), "mean": float(d.mean()), "median": float(np.median(d)),
            "frac_improved": float((d > 0).mean())}
