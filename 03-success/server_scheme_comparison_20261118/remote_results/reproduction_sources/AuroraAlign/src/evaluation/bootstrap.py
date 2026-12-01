"""Event-level bootstrap and paired tests."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def bootstrap_ci(values: Sequence[float], iters: int = 2000, ci: float = 0.95, seed: int = 0):
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, size=(iters, v.size), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(bs, (1 - ci) / 2 * 100)), float(np.percentile(bs, (1 + ci) / 2 * 100))


def paired_event_bootstrap(diffs_by_event: Dict[str, float], iters: int = 2000, seed: int = 0):
    """Resample *events*, not patches: diffs_by_event maps event id -> mean difference."""
    vals = np.array([v for v in diffs_by_event.values() if np.isfinite(v)], float)
    if vals.size < 3:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(vals, size=vals.size, replace=True).mean() for _ in range(iters)])
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sign_test(diffs: Sequence[float]) -> float:
    """Two-sided sign test p-value for a set of paired differences."""
    from scipy import stats as sps

    d = np.asarray([x for x in diffs if np.isfinite(x) and x != 0], float)
    if d.size == 0:
        return float("nan")
    k = int((d > 0).sum())
    return float(sps.binomtest(k, len(d), 0.5).pvalue)
