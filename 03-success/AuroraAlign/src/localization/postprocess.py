"""NMS, top-K selection and image-level thresholding (post-processing)."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .patch_generator import nms


def topk_boxes(boxes: np.ndarray, scores: np.ndarray, k: int = 5, iou: float = 0.3) -> Tuple[List, List[float]]:
    idx = nms(boxes, scores, iou)[:k]
    return [tuple(boxes[i]) for i in idx], [float(scores[i]) for i in idx]


def choose_threshold(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Image-level F1-optimal threshold, computed on validation only."""
    pos = np.asarray([s for s in pos_scores if np.isfinite(s)], float)
    neg = np.asarray([s for s in neg_scores if np.isfinite(s)], float)
    if pos.size == 0:
        return 0.0
    cand = np.unique(np.concatenate([pos, neg])) if neg.size else np.unique(pos)
    best_thr, best_f1 = float(cand[0]), -1.0
    for thr in cand:
        tp = int((pos >= thr).sum()); fn = int((pos < thr).sum())
        fp = int((neg >= thr).sum()) if neg.size else 0
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_thr
