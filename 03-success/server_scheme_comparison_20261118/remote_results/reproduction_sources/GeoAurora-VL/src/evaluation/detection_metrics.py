"""Image-level classification / detection metrics with explicit sample sets."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def binary_metrics(y: np.ndarray, s: np.ndarray, threshold: float) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(s) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = 2 * prec * sens / (prec + sens) if (tp + fp and tp + fn and (prec + sens) > 0) else float("nan")
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(float(prec), 4), "recall": round(float(sens), 4),
        "f1": round(float(f1), 4),
        "balanced_accuracy": round(float((sens + spec) / 2), 4) if np.isfinite(sens) and np.isfinite(spec) else float("nan"),
        "false_positive_rate": round(float(fp / (fp + tn)), 4) if (fp + tn) else float("nan"),
        "specificity": round(float(spec), 4), "threshold": float(threshold),
        "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
    }


def confusion_samples(y: np.ndarray, s: np.ndarray, ids: List[str], threshold: float) -> Dict[str, List[str]]:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(s) >= threshold).astype(int)
    out = {"tp": [], "fp": [], "tn": [], "fn": []}
    for i, iid in enumerate(ids):
        if pred[i] == 1 and y[i] == 1:
            key = "tp"
        elif pred[i] == 1 and y[i] == 0:
            key = "fp"
        elif pred[i] == 0 and y[i] == 1:
            key = "fn"
        else:
            key = "tn"
        out[key].append(iid)
    return out


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def select_threshold(y_val: np.ndarray, s_val: np.ndarray) -> float:
    from sklearn.metrics import roc_curve

    y_val = np.asarray(y_val).astype(int)
    if len(np.unique(y_val)) < 2:
        return float(np.median(s_val)) if len(s_val) else 0.0
    fpr, tpr, thr = roc_curve(y_val, np.asarray(s_val))
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def bootstrap_ci(values, iters: int = 2000, ci: float = 0.95, seed: int = 0) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    m = v.mean()
    boots = rng.choice(v, size=(iters, v.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(m), float(lo), float(hi)
