"""Score fusion: s = s_base + λ · zscore(s_diff) and candidate-relative gates."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def zscore_per_image(scores: np.ndarray, rows_by_image: Dict[str, np.ndarray]) -> np.ndarray:
    s = np.asarray(scores, float)
    out = np.zeros_like(s)
    for _, rows in rows_by_image.items():
        if len(rows) == 0:
            continue
        mu, sd = np.nanmean(s[rows]), np.nanstd(s[rows])
        out[rows] = (s[rows] - mu) / max(sd, 1e-9)
    return out


def fuse(base: np.ndarray, diff: np.ndarray, lam: float,
         rows_by_image: Optional[Dict[str, np.ndarray]] = None,
         gate: Optional[np.ndarray] = None) -> np.ndarray:
    b = np.asarray(base, float)
    d = np.asarray(diff, float)
    if rows_by_image is not None:
        d = zscore_per_image(d, rows_by_image)
    if gate is not None:
        d = d * np.asarray(gate, float)
    return b + float(lam) * d


def select_lambda(base, diff, rows_by_image, evaluate_fn, grid) -> Dict:
    """Pick λ on inner-validation data only; ``evaluate_fn(scores)`` -> metrics."""
    best = None
    for lam in grid:
        s = fuse(base, diff, lam, rows_by_image)
        m = evaluate_fn(s)
        key = float(m.get("recall@5_iou0.5", 0)) + 0.01 * float(m.get("mean_best_iou@5", 0))
        if best is None or key > best["score"]:
            best = {"lam": float(lam), "score": key, "metrics": m}
    return best
