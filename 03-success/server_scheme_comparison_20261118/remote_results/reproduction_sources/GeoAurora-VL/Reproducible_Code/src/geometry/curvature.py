"""Curvature descriptors of an ordered skeleton path.

The path is resampled by arc length and smoothed before finite differences are
taken, because raw pixel-level curvature of a 1-px skeleton is dominated by
discretisation noise.  All curvature values are reported in units of 1/pixel of
the *working resolution* (crops are resampled to a fixed square size), and are
additionally normalised by the crop size so that they can be compared across
scales.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.ndimage import gaussian_filter1d


def resample_path(path: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Uniform arc-length resampling of an (n,2) [y,x] path."""
    if len(path) < 2:
        return path.astype(float)
    p = path.astype(float)
    d = np.sqrt(((np.diff(p, axis=0)) ** 2).sum(axis=1))
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] < step * 2:
        return p
    u = np.arange(0, s[-1], step)
    y = np.interp(u, s, p[:, 0])
    x = np.interp(u, s, p[:, 1])
    return np.stack([y, x], axis=1)


def smooth_path(points: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(points) < 4:
        return points
    return np.stack([gaussian_filter1d(points[:, 0], sigma, mode="nearest"),
                     gaussian_filter1d(points[:, 1], sigma, mode="nearest")], axis=1)


def curvature(points: np.ndarray) -> np.ndarray:
    """Discrete curvature kappa = (x'y'' - y'x'') / (x'^2 + y'^2)^{3/2}."""
    if len(points) < 3:
        return np.zeros(0)
    y = points[:, 0]
    x = points[:, 1]
    xp, yp = np.gradient(x), np.gradient(y)
    xpp, ypp = np.gradient(xp), np.gradient(yp)
    denom = np.power(xp ** 2 + yp ** 2, 1.5)
    k = np.where(denom > 1e-9, (xp * ypp - yp * xpp) / np.maximum(denom, 1e-9), 0.0)
    return k


def turning_angle(points: np.ndarray) -> np.ndarray:
    """Signed turning angle increments dtheta (radians) between consecutive segments."""
    if len(points) < 3:
        return np.zeros(0)
    dy = np.diff(points[:, 0])
    dx = np.diff(points[:, 1])
    th = np.arctan2(dy, dx)
    d = np.diff(th)
    d = (d + np.pi) % (2 * np.pi) - np.pi     # wrap to (-pi, pi]
    return d


def path_features(path: np.ndarray, size: int, cfg: Dict) -> Dict[str, float]:
    """Curvature / turning descriptors for one path at several smoothing scales."""
    step = float(cfg.get("resample_step", 1.0))
    sigmas = cfg.get("smooth_sigmas", [1.0, 2.0, 3.0])
    p = resample_path(path, step)
    if len(p) < 5:
        return {}
    out: Dict[str, float] = {}
    abs_k_all, high_frac_all = [], []
    for s in sigmas:
        ps = smooth_path(p, float(s))
        k = curvature(ps)
        if k.size == 0:
            continue
        ak = np.abs(k)
        thr = np.quantile(ak, float(cfg.get("high_curvature_quantile", 0.8)))
        tag = f"s{s:g}"
        out[f"kappa_mean_{tag}"] = float(ak.mean())
        out[f"kappa_max_{tag}"] = float(ak.max())
        out[f"kappa_std_{tag}"] = float(ak.std())
        out[f"kappa_highfrac_{tag}"] = float((ak > max(thr, 1e-9)).mean())
        # absolute, scale-free high-curvature fraction: kappa*size > 0.8 means the
        # local radius of curvature is smaller than ~1.25 crop widths
        out[f"kappa_hifrac_abs_{tag}"] = float((ak * size > 0.8).mean())
        # spatial concentration: normalised entropy of |kappa| along the path
        w = ak / max(ak.sum(), 1e-9)
        ent = float(-(w * np.log(w + 1e-12)).sum() / np.log(len(w))) if len(w) > 2 else 0.0
        out[f"kappa_entropy_{tag}"] = ent
        abs_k_all.append(ak.mean())
        high_frac_all.append(out[f"kappa_highfrac_{tag}"])
        # scale-normalised curvature (radius / crop size)
        out[f"kappa_norm_mean_{tag}"] = float(ak.mean() * size)
    dt = turning_angle(smooth_path(p, float(sigmas[-1])))
    if dt.size:
        out["turning_abs_sum"] = float(np.abs(dt).sum())
        out["turning_net"] = float(abs(dt.sum()))
        out["turning_max_abs"] = float(np.abs(dt).max())
        out["turning_per_length"] = float(np.abs(dt).sum() / max(len(p), 1))
        # continuity of turning: fraction of steps whose sign matches the local majority
        sgn = np.sign(dt)
        out["turning_sign_consistency"] = float(abs(sgn.mean()))
        # concentration: share of the total absolute turning in the sharpest 20% steps
        adt = np.sort(np.abs(dt))[::-1]
        k20 = max(1, int(0.2 * len(adt)))
        out["turning_concentration"] = float(adt[:k20].sum() / max(adt.sum(), 1e-9))
    out["kappa_scale_stability"] = float(np.std(abs_k_all) / (np.mean(abs_k_all) + 1e-9)) if abs_k_all else float("nan")
    out["path_length_px"] = float(len(p) * step)
    out["path_length_norm"] = float(len(p) * step / size)
    return out


def aggregate_paths(paths: List[np.ndarray], size: int, cfg: Dict) -> Dict[str, float]:
    """Aggregate path features over the skeleton, weighted by path length."""
    if not paths:
        return {}
    feats, weights = [], []
    for p in paths:
        f = path_features(p, size, cfg)
        if f:
            feats.append(f)
            weights.append(f["path_length_px"])
    if not feats:
        return {}
    weights = np.asarray(weights)
    weights = weights / weights.sum()
    keys = set.intersection(*[set(f) for f in feats])
    out = {}
    for k in keys:
        vals = np.array([f[k] for f in feats])
        out[k] = float(np.nansum(vals * weights))
        out[f"{k}_max"] = float(np.nanmax(vals))
    return out
