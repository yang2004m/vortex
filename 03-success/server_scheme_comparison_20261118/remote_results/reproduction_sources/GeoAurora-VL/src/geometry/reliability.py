"""Geometry reliability q_g in [0,1] — every factor has an explicit definition.

    q_g = clip( coverage_term * snr_term * continuity_term * stability_term
                * edge_term * route_term , 0, 1 )

* coverage_term  : structure coverage must be neither empty nor saturated
* snr_term       : line response inside the mask vs outside
* continuity_term: longest path / total skeleton length (fragmented skeletons are
                   unreliable)
* stability_term : 1 / (1 + CV) of (skeleton length, mean |curvature|) across two
                   independent preprocessing variants and two thresholds
* edge_term      : penalty when most of the skeleton lies within a few pixels of
                   the window border (cropped structure)
* route_term     : agreement between the Hessian (frangi) and the morphological
                   (top-hat) skeleton routes

No constant is used as a fake confidence: when a factor cannot be computed the
reliability is set to 0 and `q_g_reason` records why.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def coverage_term(cov: float, cfg: Dict) -> float:
    lo = float(cfg.get("min_structure_coverage", 0.01))
    hi = float(cfg.get("max_structure_coverage", 0.35))
    if cov < lo:
        return _clip01(cov / max(lo, 1e-9))
    if cov > hi:
        return _clip01(1.0 - (cov - hi) / max(hi, 1e-9))
    return 1.0


def snr_term(snr: float, cfg: Dict) -> float:
    lo = float(cfg.get("min_snr", 1.5))
    return _clip01((snr - 1.0) / max(lo - 1.0, 1e-9))


def continuity_term(continuity: float, cfg: Dict) -> float:
    lo = float(cfg.get("min_continuity", 0.25))
    return _clip01(continuity / max(lo, 1e-9))


def edge_term(skeleton: np.ndarray, margin: int) -> float:
    if not skeleton.any():
        return 0.0
    ys, xs = np.nonzero(skeleton)
    h, w = skeleton.shape
    near = ((ys < margin) | (xs < margin) | (ys >= h - margin) | (xs >= w - margin))
    frac = float(near.mean())
    return _clip01(1.0 - frac)


def stability_term(measures: List[float]) -> float:
    v = np.array([m for m in measures if np.isfinite(m) and m > 0], float)
    if v.size < 2:
        return 0.0
    cv = float(v.std() / (v.mean() + 1e-9))
    return _clip01(1.0 / (1.0 + 3.0 * cv))


def route_term(agreement: float) -> float:
    if not np.isfinite(agreement):
        return 0.0
    return _clip01((agreement - 0.2) / 0.6)


def geometry_reliability(factors: Dict[str, float], cfg: Dict) -> Tuple[float, str]:
    q = 1.0
    reasons = []
    for k, v in factors.items():
        if v is None or not np.isfinite(v):
            reasons.append(f"{k}=nan")
            v = 0.0
        q *= float(v)
        if float(v) < 0.3:
            reasons.append(f"{k}={v:.2f}")
    return _clip01(q), (";".join(reasons) if reasons else "ok")
