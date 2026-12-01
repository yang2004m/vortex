"""Image-level detection / rejection metrics."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def detection_metrics(pos_scores: Sequence[float], neg_scores: Sequence[float],
                      threshold: float) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    pos = np.asarray([s for s in pos_scores if np.isfinite(s)], float)
    neg = np.asarray([s for s in neg_scores if np.isfinite(s)], float)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    pred = (s >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec == prec and rec == rec and prec + rec > 0) else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    tpr = rec
    auc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")
    ap = float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float("nan")
    # FPR at TPR >= 0.9
    fpr90 = float("nan")
    if len(pos) and len(neg):
        thr90 = float(np.quantile(pos, 0.1))
        fpr90 = float((neg >= thr90).mean())
    return {"threshold": round(float(threshold), 5), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": round(float(prec), 4), "recall_tpr": round(float(rec), 4),
            "f1": round(float(f1), 4), "fpr": round(float(fpr), 4),
            "roc_auc": round(auc, 4), "pr_auc": round(ap, 4), "fpr_at_tpr90": round(fpr90, 4),
            "n_pos_images": int(len(pos)), "n_neg_images": int(len(neg))}
