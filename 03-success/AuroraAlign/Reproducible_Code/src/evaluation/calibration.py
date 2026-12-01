"""Score calibration utilities (threshold selection is validation-only)."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def calibrate_scores(scores: Dict[str, float], method: str = "none") -> Dict[str, float]:
    """Optional per-image normalisation of candidate scores (kept monotone per image)."""
    if method == "none":
        return scores
    v = np.array(list(scores.values()), float)
    if method == "zscore":
        mu, sd = np.nanmean(v), np.nanstd(v) + 1e-9
        return {k: (s - mu) / sd for k, s in scores.items()}
    raise ValueError(method)


def threshold_report(pos: Sequence[float], neg: Sequence[float], threshold: float) -> Dict[str, float]:
    from evaluation.detection_metrics import detection_metrics

    return detection_metrics(pos, neg, threshold)
