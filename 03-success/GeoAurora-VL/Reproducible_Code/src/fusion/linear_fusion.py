"""Geometry-Semantic Candidate Re-ranking (GSCR) — linear and reliability-aware fusion."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def fusion_linear(sem_z: np.ndarray, geo_z: np.ndarray, alpha: float) -> np.ndarray:
    """S = alpha * S_sem + (1 - alpha) * S_geo  (both already calibrated)."""
    return alpha * sem_z + (1.0 - alpha) * geo_z


def fusion_reliability(sem_z: np.ndarray, geo_z: np.ndarray, q: np.ndarray, lam: float) -> np.ndarray:
    """S = (1 - lam*q) * S_sem + lam*q * S_geo, q in [0,1] the geometry reliability."""
    w = np.clip(lam * q, 0.0, 1.0)
    return (1.0 - w) * sem_z + w * geo_z


def sweep_linear(sem_z, geo_z, alphas=(0.0, 0.25, 0.5, 0.75, 1.0)) -> Dict[float, np.ndarray]:
    return {float(a): fusion_linear(sem_z, geo_z, float(a)) for a in alphas}


def sweep_reliability(sem_z, geo_z, q, lams=(0.0, 0.25, 0.5, 0.75, 1.0)) -> Dict[float, np.ndarray]:
    return {float(l): fusion_reliability(sem_z, geo_z, q, float(l)) for l in lams}


def within_image_ranking_auc(df: pd.DataFrame, score_col: str, image_col: str = "image_id",
                             label_col: str = "is_positive", ignore_col: str | None = "ignore") -> float:
    """AUC of ranking the GT-matching windows above the other windows of the same image.

    Windows labelled `ignore` are dropped (the annotation is incomplete, so an
    unannotated window in a vortex image is neither positive nor negative).
    """
    aucs, weights = [], []
    for image_id, g in df.groupby(image_col):
        if ignore_col and ignore_col in g:
            g = g[~g[ignore_col].astype(bool)]
        pos = g[g[label_col].astype(bool)][score_col].to_numpy(float)
        neg = g[~g[label_col].astype(bool)][score_col].to_numpy(float)
        if len(pos) == 0 or len(neg) == 0:
            continue
        wins = 0.0
        for p in pos:
            wins += (p > neg).sum() + 0.5 * (p == neg).sum()
        aucs.append(wins / (len(pos) * len(neg)))
        weights.append(len(pos) * len(neg))
    if not aucs:
        return float("nan")
    return float(np.average(aucs, weights=weights))
