"""Proposal selection strategies with equal total budget (no GT used)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np


def _centres(boxes: np.ndarray):
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    size = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    return np.stack([cx, cy], 1), np.maximum(size, 1.0)


def _nms(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.3) -> List[int]:
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = int(order[0]); keep.append(i)
        if len(order) == 1:
            break
        b = boxes[i]
        rest = order[1:]
        x0 = np.maximum(b[0], boxes[rest, 0]); y0 = np.maximum(b[1], boxes[rest, 1])
        x1 = np.minimum(b[2], boxes[rest, 2]); y1 = np.minimum(b[3], boxes[rest, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        a = (b[2] - b[0]) * (b[3] - b[1])
        ar = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(a + ar - inter, 1e-9)
        order = rest[iou <= thr]
    return keep


def select_s0(boxes, scores, scales, n, cfg):
    return np.argsort(-scores)[:n].tolist()


def select_s1(boxes, scores, scales, n, cfg):
    return _nms(boxes, scores, float(cfg["selection"]["nms_iou"]))[:n]


def select_s2(boxes, scores, scales, n, cfg):
    centres, size = _centres(boxes)
    keep: List[int] = []
    min_d = float(cfg["selection"]["diversity_min_centre_dist"])
    for i in np.argsort(-scores):
        if len(keep) >= n:
            break
        ok = True
        for j in keep:
            d = np.hypot(centres[i, 0] - centres[j, 0], centres[i, 1] - centres[j, 1])
            if d < min_d * max(size[i], size[j]):
                ok = False
                break
        if ok:
            keep.append(int(i))
    if len(keep) < n:
        for i in np.argsort(-scores):
            if int(i) not in keep:
                keep.append(int(i))
            if len(keep) >= n:
                break
    return keep[:n]


def select_s3(boxes, scores, scales, n, cfg):
    order = np.argsort(-scores)
    buckets = {}
    for i in order:
        buckets.setdefault(str(scales[i]), []).append(int(i))
    keep, keys = [], sorted(buckets)
    while len(keep) < n and any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k] and len(keep) < n:
                keep.append(buckets[k].pop(0))
    return keep[:n]


def select_s4(boxes, scores, scales, n, cfg):
    order = np.argsort(-scores)
    buckets = {}
    for i in order:
        buckets.setdefault(str(scales[i]), []).append(int(i))
    quota = cfg["selection"].get("per_scale_quota", {"small": 2, "medium": 2, "large": 1})
    total_q = sum(quota.values())
    keep = []
    for k, q in quota.items():
        take = max(1, int(round(n * q / total_q)))
        keep += buckets.get(k, [])[:take]
    for i in order:
        if len(keep) >= n:
            break
        if i not in keep:
            keep.append(int(i))
    return keep[:n]
