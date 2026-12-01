"""Candidate Oracle utilities."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from evaluation.metrics import iou


def all_candidate_oracle(boxes: Sequence, gt) -> float:
    return max((iou(b, gt) for b in boxes), default=0.0)


def topn_oracle(boxes: np.ndarray, scores: np.ndarray, gt, n: int) -> float:
    order = np.argsort(-np.asarray(scores))[:n]
    return max((iou(boxes[i], gt) for i in order), default=0.0)


def coverage(oracles: Sequence[float], thr: float = 0.5) -> float:
    a = np.asarray(oracles, float)
    return float((a >= thr).mean())
