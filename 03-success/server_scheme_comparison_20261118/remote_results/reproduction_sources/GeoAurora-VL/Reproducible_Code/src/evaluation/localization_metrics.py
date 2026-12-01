"""Localisation metrics — audited, unit-tested implementation.

Design rules that the previous study violated and that are enforced here:

1. **One sample set per metric.**  Image-level detection metrics are computed on
   one explicit list of image ids (positives + negatives), never by mixing an
   `E1` negative pool with an `E3` negative pool.
2. **Localisation and classification are separate.**  Recall@K / Pointing /
   IoU use only images with a trustworthy box; image-level F1 uses only images
   whose label is known.  Instance-level AP is only computed when the caller
   declares the annotation complete; otherwise `instance_ap` returns NaN with a
   reason.
3. **No silent ambiguity.**  Every metric function returns the ids it used,
   so the denominator behind each number can be listed.
4. **Proposal oracle is diagnostic only** and is never used to filter the final
   predictions of the evaluated method.

Boxes are `[xmin, ymin, xmax, ymax]` in original-image pixel coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Box = Sequence[float]


# ---------------------------------------------------------------------------
# IoU
# ---------------------------------------------------------------------------
def iou(a: Box, b: Box) -> float:
    ax0, ay0, ax1, ay1 = [float(v) for v in a]
    bx0, by0, bx1, by1 = [float(v) for v in b]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    ua = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    ub = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = ua + ub - inter
    return float(inter / union) if union > 0 else 0.0


def iou_matrix(preds: Sequence[Box], gts: Sequence[Box]) -> np.ndarray:
    m = np.zeros((len(preds), len(gts)), np.float64)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            m[i, j] = iou(p, g)
    return m


# ---------------------------------------------------------------------------
# matching
# ---------------------------------------------------------------------------
def greedy_match(preds: Sequence[Box], gts: Sequence[Box], thr: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Greedy one-to-one matching, higher IoU first.

    Returns (matches, unmatched_pred_idx, unmatched_gt_idx).
    Each prediction can match at most one GT and vice versa (this is what the
    spec requires: "一个预测框重复匹配多个真实框" must be prevented).
    """
    if len(preds) == 0 or len(gts) == 0:
        return [], list(range(len(preds))), list(range(len(gts)))
    m = iou_matrix(preds, gts)
    order = np.dstack(np.unravel_index(np.argsort(-m, axis=None), m.shape))[0]
    used_p, used_g = set(), set()
    matches: List[Tuple[int, int]] = []
    for pi, gi in order:
        if m[pi, gi] < thr:
            break
        if pi in used_p or gi in used_g:
            continue
        used_p.add(int(pi)); used_g.add(int(gi))
        matches.append((int(pi), int(gi)))
    return matches, [i for i in range(len(preds)) if i not in used_p], [j for j in range(len(gts)) if j not in used_g]


# ---------------------------------------------------------------------------
# ranking metrics (per image, then aggregated)
# ---------------------------------------------------------------------------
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
    """image is a hit iff any of its top-k boxes has IoU >= thr with any GT box."""
    out = {}
    for image_id, gts in gt.items():
        if image_id not in preds or not gts:
            out[image_id] = False
            continue
        boxes = preds[image_id].top(k)
        out[image_id] = any(iou(b, g) >= thr for b in boxes for g in gts)
    return out


def best_iou_at_k(preds: Dict[str, ImagePrediction], gt: Dict[str, List[Box]], k: int) -> Dict[str, float]:
    out = {}
    for image_id, gts in gt.items():
        if image_id not in preds or not gts:
            out[image_id] = 0.0
            continue
        boxes = preds[image_id].top(k)
        out[image_id] = max((iou(b, g) for b in boxes for g in gts), default=0.0)
    return out


def pointing_at_k(preds: Dict[str, ImagePrediction], gt: Dict[str, List[Box]],
                  k: int = 1) -> Dict[str, bool]:
    """centre of the k-th ranked box falls inside any GT box."""
    out = {}
    for image_id, gts in gt.items():
        if image_id not in preds or not gts:
            out[image_id] = False
            continue
        boxes = preds[image_id].top(k)
        if not boxes:
            out[image_id] = False
            continue
        b = boxes[-1]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        out[image_id] = any(g[0] <= cx <= g[2] and g[1] <= cy <= g[3] for g in gts)
    return out


def box_center_error(preds: Dict[str, ImagePrediction], gt: Dict[str, List[Box]], k: int = 1) -> Dict[str, float]:
    out = {}
    for image_id, gts in gt.items():
        if image_id not in preds or not gts:
            continue
        boxes = preds[image_id].top(k)
        if not boxes:
            continue
        b = boxes[0]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        out[image_id] = min(float(np.hypot(cx - (g[0] + g[2]) / 2, cy - (g[1] + g[3]) / 2)) for g in gts)
    return out


def proposal_oracle_iou(proposals: Sequence[Box], gts: Sequence[Box]) -> float:
    """Diagnostic only: best IoU reachable by any proposal (never used for filtering)."""
    if not proposals or not gts:
        return 0.0
    return float(iou_matrix(proposals, gts).max())


def proposal_recall_at_iou(proposals: Sequence[Box], gts: Sequence[Box], thr: float) -> bool:
    return proposal_oracle_iou(proposals, gts) >= thr


# ---------------------------------------------------------------------------
# image-level detection / classification metrics
# ---------------------------------------------------------------------------
@dataclass
class DetectionConfusion:
    tp: int
    fp: int
    tn: int
    fn: int
    tp_ids: List[str]
    fp_ids: List[str]
    tn_ids: List[str]
    fn_ids: List[str]
    threshold: float

    def as_row(self, prefix: str = "") -> Dict[str, object]:
        p = prefix
        p_den = self.tp + self.fp
        r_den = self.tp + self.fn
        prec = self.tp / p_den if p_den else float("nan")
        rec = self.tp / r_den if r_den else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (p_den and r_den and (prec + rec) > 0) else float("nan")
        fpr = self.fp / (self.fp + self.tn) if (self.fp + self.tn) else float("nan")
        acc = (self.tp + self.tn) / max(1, self.tp + self.tn + self.fp + self.fn)
        return {
            f"{p}tp": self.tp, f"{p}fp": self.fp, f"{p}tn": self.tn, f"{p}fn": self.fn,
            f"{p}precision": round(prec, 4), f"{p}recall": round(rec, 4), f"{p}f1": round(f1, 4),
            f"{p}false_positive_rate": round(fpr, 4), f"{p}accuracy": round(acc, 4),
            f"{p}threshold": round(self.threshold, 6),
            f"{p}n_pos": self.tp + self.fn, f"{p}n_neg": self.tn + self.fp,
        }


def image_detection_confusion(pos_scores: Dict[str, float], neg_scores: Dict[str, float],
                              threshold: float) -> DetectionConfusion:
    """Image-level: positive image with score>=thr is TP, negative image with score>=thr is FP.

    `pos_scores` and `neg_scores` must be *complete* pools of the evaluated
    sample (the caller is responsible for that; ids are returned for auditing).
    """
    tp = [i for i, s in pos_scores.items() if s >= threshold]
    fn = [i for i, s in pos_scores.items() if s < threshold]
    fp = [i for i, s in neg_scores.items() if s >= threshold]
    tn = [i for i, s in neg_scores.items() if s < threshold]
    return DetectionConfusion(len(tp), len(fp), len(tn), len(fn), sorted(tp), sorted(fp), sorted(tn), sorted(fn), threshold)


def select_threshold_f1(pos_scores: Dict[str, float], neg_scores: Dict[str, float]) -> float:
    pos_v = np.asarray(list(pos_scores.values()), float)
    neg_v = np.asarray(list(neg_scores.values()), float)
    parts = [v for v in (pos_v, neg_v) if v.size > 0]
    if not parts:
        return float("nan")
    vals = np.unique(np.concatenate(parts))
    best_thr, best_f1 = float(vals[0]), -1.0
    for thr in vals:
        c = image_detection_confusion(pos_scores, neg_scores, float(thr))
        p = c.tp / (c.tp + c.fp) if (c.tp + c.fp) else 0.0
        r = c.tp / (c.tp + c.fn) if (c.tp + c.fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_thr


# ---------------------------------------------------------------------------
# instance-level AP (only when the annotation is declared complete)
# ---------------------------------------------------------------------------
def instance_ap(preds: Dict[str, ImagePrediction], gt: Dict[str, List[Box]],
                iou_thr: float, n_pos: Optional[int] = None,
                annotation_complete: bool = False,
                background_images: Optional[Iterable[str]] = None) -> Dict[str, object]:
    """COCO-style all-point AP, computed only when the annotation is complete.

    Returns {'ap': value, 'reason': str, 'n_gt': n, 'n_pred': n}.
    When `annotation_complete` is False the function refuses to emit a number
    (this is the situation of the present dataset: one box per image,
    `annotation_complete` unknown, unannotated vortices cannot be excluded).
    """
    if not annotation_complete:
        return {"ap": float("nan"), "reason": "annotation_complete=False (incomplete / unverified)",
                "n_gt": sum(len(v) for v in gt.values()), "n_pred": 0}
    all_images = sorted(set(gt) | set(background_images or []))
    npos = n_pos if n_pos is not None else sum(len(v) for v in gt.values())
    records = []
    for image_id in all_images:
        gts = gt.get(image_id, [])
        p = preds.get(image_id)
        if p is None or len(p.boxes) == 0:
            continue
        order = np.argsort(-np.asarray(p.scores, float))
        boxes = [p.boxes[i] for i in order]
        scores = [p.scores[i] for i in order]
        m = iou_matrix(boxes, gts) if gts else np.zeros((len(boxes), 0))
        matched = set()
        for i, b in enumerate(boxes):
            best_j, best_iou = -1, -1.0
            for j in range(len(gts)):
                if j in matched:
                    continue
                if m[i, j] > best_iou:
                    best_iou, best_j = m[i, j], j
            tp = best_iou >= iou_thr
            if tp:
                matched.add(best_j)
            records.append({"image_id": image_id, "score": scores[i], "tp": bool(tp)})
    if not records:
        return {"ap": 0.0 if npos else float("nan"), "reason": "no predictions", "n_gt": npos, "n_pred": 0}
    records.sort(key=lambda r: -r["score"])
    tp = np.array([r["tp"] for r in records], float)
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    rec = ctp / max(npos, 1)
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    # all-point interpolation
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return {"ap": ap, "reason": "ok", "n_gt": npos, "n_pred": len(records)}
