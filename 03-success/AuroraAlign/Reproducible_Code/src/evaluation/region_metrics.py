"""Region-level metrics (GT-region crops vs reliable negative regions)."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    m = np.isfinite(s)
    if m.sum() < 4 or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], s[m]))


def region_metrics(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score

    pos = np.asarray([s for s in pos_scores if np.isfinite(s)], float)
    neg = np.asarray([s for s in neg_scores if np.isfinite(s)], float)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    auc = _auc(y, s)
    ap = float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float("nan")
    thr = float(np.median(s))
    pred = (s >= thr).astype(int)
    ba = 0.5 * ((pred[y == 1].mean() if (y == 1).any() else np.nan) +
                (1 - pred[y == 0].mean() if (y == 0).any() else np.nan))
    margin = float(np.median(pos) - np.median(neg)) if len(pos) and len(neg) else float("nan")
    return {"region_auc": round(auc, 4), "region_pr_auc": round(ap, 4),
            "region_balanced_acc": round(float(ba), 4), "region_margin": round(margin, 4),
            "n_pos": int(len(pos)), "n_neg": int(len(neg))}
