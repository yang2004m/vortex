"""Spatial diversity / NMS helpers for proposal selection."""
from __future__ import annotations

import numpy as np


def nms_indices(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.3):
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = int(order[0]); keep.append(i)
        if len(order) == 1:
            break
        b = boxes[i]; rest = order[1:]
        x0 = np.maximum(b[0], boxes[rest, 0]); y0 = np.maximum(b[1], boxes[rest, 1])
        x1 = np.minimum(b[2], boxes[rest, 2]); y1 = np.minimum(b[3], boxes[rest, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        a = (b[2] - b[0]) * (b[3] - b[1])
        ar = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(a + ar - inter, 1e-9)
        order = rest[iou <= thr]
    return keep


def diverse_indices(boxes: np.ndarray, scores: np.ndarray, n: int, min_dist_frac: float = 0.35):
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    size = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    keep = []
    for i in np.argsort(-scores):
        if all(np.hypot(cx[i] - cx[j], cy[i] - cy[j]) >= min_dist_frac * max(size[i], size[j])
               for j in keep):
            keep.append(int(i))
        if len(keep) >= n:
            break
    return keep
