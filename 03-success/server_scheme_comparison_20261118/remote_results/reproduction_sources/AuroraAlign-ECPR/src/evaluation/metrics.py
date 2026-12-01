"""Evaluation metrics (self-contained, audited definitions).

Same definitions as the audited GeoAurora-VL / AuroraAlign metric code:
  * Recall@K@IoU: an image is a hit if any of its top-K boxes has IoU >= thr
    with the (single) ground-truth box;
  * Best IoU@K: maximum IoU over the top-K boxes;
  * Pointing@K: centre of the K-th ranked box falls inside a GT box;
  * image-level FPR: negative images whose image score >= the validation
    threshold;
  * instance AP is refused (annotation completeness unknown).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats as sstats

Box = Sequence[float]


def iou(a: Box, b: Box) -> float:
    ax0, ay0, ax1, ay1 = [float(v) for v in a]
    bx0, by0, bx1, by1 = [float(v) for v in b]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    ub = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = ua + ub - inter
    return float(inter / union) if union > 0 else 0.0


@dataclass
class ImagePrediction:
    image_id: str
    boxes: List[Box]
    scores: List[float]
    extra: Dict[str, object] = field(default_factory=dict)

    def top(self, k: int) -> List[Box]:
        order = np.argsort(-np.asarray(self.scores, dtype=float))[:k]
        return [self.boxes[i] for i in order]


def recall_at_k(preds: Dict[str, ImagePrediction], gt: Dict[str, List[Box]],
                k: int, thr: float) -> Dict[str, bool]:
    out = {}
    for iid, gts in gt.items():
        p = preds.get(iid)
        if p is None or not gts:
            out[iid] = False
            continue
        out[iid] = any(iou(b, g) >= thr for b in p.top(k) for g in gts)
    return out


def best_iou_at_k(preds: Dict[str, ImagePrediction], gt: Dict[str, List[Box]],
                  k: int) -> Dict[str, float]:
    out = {}
    for iid, gts in gt.items():
        p = preds.get(iid)
        if p is None or not gts:
            out[iid] = 0.0
            continue
        out[iid] = max((iou(b, g) for b in p.top(k) for g in gts), default=0.0)
    return out


def pointing_at_k(preds: Dict[str, ImagePrediction], gt: Dict[str, List[Box]],
                  k: int = 1) -> Dict[str, bool]:
    out = {}
    for iid, gts in gt.items():
        p = preds.get(iid)
        if p is None or not gts:
            out[iid] = False
            continue
        boxes = p.top(k)
        if not boxes:
            out[iid] = False
            continue
        b = boxes[-1]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        out[iid] = any(g[0] <= cx <= g[2] and g[1] <= cy <= g[3] for g in gts)
    return out


def localisation_metrics(preds: Dict[str, ImagePrediction], gt: Dict[str, List[Box]],
                         iou_thresholds: Sequence[float] = (0.3, 0.5, 0.75),
                         ks: Sequence[int] = (1, 5)) -> Dict[str, float]:
    out: Dict[str, float] = {"n_pos_images": len([i for i in gt if i in preds])}
    if not out["n_pos_images"]:
        return out
    for k in ks:
        for t in iou_thresholds:
            out[f"recall@{k}_iou{t}"] = round(float(np.mean(list(recall_at_k(preds, gt, k, t).values()))), 4)
        out[f"pointing@{k}"] = round(float(np.mean(list(pointing_at_k(preds, gt, k).values()))), 4)
    bi = best_iou_at_k(preds, gt, max(ks))
    out[f"mean_best_iou@{max(ks)}"] = round(float(np.mean(list(bi.values()))), 4)
    out[f"median_best_iou@{max(ks)}"] = round(float(np.median(list(bi.values()))), 4)
    return out


# ---------------------------------------------------------------------------
def select_threshold_f1(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    pos = np.asarray([s for s in pos_scores if np.isfinite(s)], float)
    neg = np.asarray([s for s in neg_scores if np.isfinite(s)], float)
    if pos.size == 0:
        return float("nan")
    vals = np.unique(np.concatenate([pos, neg])) if neg.size else np.unique(pos)
    best, best_f1 = float(vals[0]), -1.0
    for thr in vals:
        tp = int((pos >= thr).sum()); fn = int((pos < thr).sum())
        fp = int((neg >= thr).sum()) if neg.size else 0
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        if f1 > best_f1:
            best, best_f1 = float(thr), f1
    return best


def detection_metrics(pos_scores: Sequence[float], neg_scores: Sequence[float],
                      threshold: float) -> Dict[str, float]:
    pos = np.asarray([s for s in pos_scores if np.isfinite(s)], float)
    neg = np.asarray([s for s in neg_scores if np.isfinite(s)], float)
    tp = int((pos >= threshold).sum()); fn = int((pos < threshold).sum())
    fp = int((neg >= threshold).sum()); tn = int((neg < threshold).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else float("nan")
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": round(float(prec), 4), "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "fpr": round(float(fp / (fp + tn)), 4) if (fp + tn) else float("nan"),
            "threshold": round(float(threshold), 6)}


def region_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    m = np.isfinite(s)
    if m.sum() < 4 or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], s[m]))


# ---------------------------------------------------------------------------
def cluster_bootstrap(values: np.ndarray, groups: np.ndarray, n_boot: int = 2000,
                      seed: int = 20261113, alpha: float = 0.05) -> Dict[str, float]:
    """Resample whole event groups (not five fold means)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        means[b] = float(np.nanmean(values[rows]))
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(np.nanmean(values)), "ci_low": float(lo), "ci_high": float(hi),
            "n_obs": int(len(values)), "n_groups": int(len(uniq))}


def paired_test(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Paired comparison a - b (same images): mean, CI, sign test, wilcoxon."""
    d = np.asarray(a, float) - np.asarray(b, float)
    m = np.isfinite(d)
    d = d[m]
    if d.size == 0:
        return {"n": 0}
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    sign_p = float(sstats.binomtest(pos, pos + neg, 0.5).pvalue) if (pos + neg) else float("nan")
    try:
        wil = float(sstats.wilcoxon(d, alternative="two-sided").pvalue) if d.size > 5 else float("nan")
    except Exception:
        wil = float("nan")
    return {"n": int(d.size), "mean_diff": round(float(d.mean()), 4),
            "median_diff": round(float(np.median(d)), 4),
            "frac_improved": round(float((d > 0).mean()), 4), "n_improved": pos,
            "n_worse": neg, "sign_test_p": sign_p, "wilcoxon_p": wil}


