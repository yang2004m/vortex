"""Score calibration and hierarchical fusion (no learned weights by default)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def zscore_per_image(scores: np.ndarray, rows_by_image: Dict[str, np.ndarray]) -> np.ndarray:
    s = np.asarray(scores, float)
    out = np.zeros_like(s)
    for _, rows in rows_by_image.items():
        if len(rows) >= 2:
            out[rows] = (s[rows] - s[rows].mean()) / max(s[rows].std(), 1e-9)
    return out


def fuse(base: np.ndarray, desc: np.ndarray, lam: float,
         rows_by_image: Optional[Dict[str, np.ndarray]] = None,
         gate: Optional[np.ndarray] = None) -> np.ndarray:
    d = zscore_per_image(desc, rows_by_image) if rows_by_image is not None else np.asarray(desc)
    if gate is not None:
        d = d * np.asarray(gate, float)
    return np.asarray(base, float) + float(lam) * d


def hierarchical_weights(scores: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    total = None
    for k, w in weights.items():
        if k not in scores:
            continue
        total = w * scores[k] if total is None else total + w * scores[k]
    return total if total is not None else np.zeros(0)
