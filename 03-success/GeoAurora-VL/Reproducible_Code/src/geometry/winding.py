"""Local winding descriptors around a candidate centre.

For a skeleton path Gamma and a candidate centre c:

    phi_i(c) = atan2(y_i - c_y, x_i - c_x)
    W(c)     = (unwrap(phi)_n - unwrap(phi)_1) / (2*pi)

`W` is **not** a topological winding number of an open curve; it is a
continuous measure of how much the polar angle around `c` accumulates along the
path.  A straight arc gives W ~ 0, a single U-turn gives |W| ~ 0.5, a spiral arm
that wraps once gives |W| ~ 1.

`total_abs` is the accumulated |dphi| (path goes back and forth around the
centre), which is a different quantity from |net|.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def _fast_spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho without p-value machinery (scipy's spearmanr is ~100x slower)."""
    if len(a) < 4:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 1e-12 else 0.0


def polar_angles(path: np.ndarray, center: Tuple[float, float]) -> np.ndarray:
    cy, cx = center
    return np.arctan2(path[:, 0] - cy, path[:, 1] - cx)


def unwrap_angles(phi: np.ndarray) -> np.ndarray:
    return np.unwrap(phi)


def winding_of_path(path: np.ndarray, center: Tuple[float, float], size: int) -> Optional[Dict[str, float]]:
    if len(path) < 6:
        return None
    cy, cx = center
    r = np.hypot(path[:, 0] - cy, path[:, 1] - cx)
    if np.median(r) < 0.12 * size:      # centre effectively on the curve -> meaningless
        return None
    phi = unwrap_angles(polar_angles(path, center))
    dphi = np.diff(phi)
    net = float(phi[-1] - phi[0])
    total_abs = float(np.abs(dphi).sum())
    W = net / (2 * np.pi)
    # fraction of the path that carries the net wrapping
    if total_abs > 1e-9:
        cum = np.concatenate([[0.0], np.cumsum(dphi)])
        span = float(np.abs(cum[-1]))
        arm_frac = span / total_abs
    else:
        arm_frac = 0.0
    # radius progression vs cumulative angle: a spiral changes radius monotonically
    cum = np.concatenate([[0.0], np.cumsum(np.abs(dphi))])
    if len(cum) > 4 and np.std(r) > 1e-6:
        radius_spearman = _fast_spearman(cum, r)
    else:
        radius_spearman = 0.0
    end_to_start = float(np.hypot(*(path[0] - path[-1])) / max(len(path), 1))
    return {
        "W": float(W), "abs_W": float(abs(W)), "total_abs": total_abs,
        "arm_frac": float(arm_frac), "radius_spearman": radius_spearman,
        "end_to_start": end_to_start, "radius_median": float(np.median(r)),
        "radius_cv": float(np.std(r) / (np.mean(r) + 1e-9)),
    }


def center_candidates(box: Sequence[float], grid: int = 8) -> List[Tuple[float, float]]:
    """Candidate centres on a regular grid inside the central 70% of the box."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx0, cy0 = x0 + 0.15 * w, y0 + 0.15 * h
    cx1, cy1 = x1 - 0.15 * w, y1 - 0.15 * h
    xs = np.linspace(cx0, cx1, grid)
    ys = np.linspace(cy0, cy1, grid)
    return [(float(y), float(x)) for y in ys for x in xs]


def angular_coverage(paths: Sequence[np.ndarray], center: Tuple[float, float],
                     n_bins: int = 24, max_radius: float | None = None) -> float:
    """Fraction of angular sectors around `center` that contain skeleton points.

    This is the feature that separates "a curve that passes by a point"
    (coverage ~0.5) from "a curve that wraps around a point" (coverage ~1.0).
    `W(c)` alone does not make that distinction, because any arc viewed from a
    centre on its concave side accumulates ~half a turn.
    """
    cy, cx = center
    pts = np.vstack([p for p in paths if len(p) > 0]) if len(paths) else np.zeros((0, 2))
    if len(pts) < 6:
        return 0.0
    r = np.hypot(pts[:, 0] - cy, pts[:, 1] - cx)
    if max_radius is not None:
        pts = pts[r <= max_radius]
        r = r[r <= max_radius]
    if len(pts) < 6:
        return 0.0
    ang = np.arctan2(pts[:, 0] - cy, pts[:, 1] - cx)
    bins = np.floor((ang + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    return float(len(np.unique(bins)) / n_bins)


def winding_descriptors(paths: Sequence[np.ndarray], centers: Sequence[Tuple[float, float]],
                        size: int, max_paths: int = 5, min_coverage: float = 0.0) -> Dict[str, float]:
    """Joint selection: largest |W| among centres that also reach `min_coverage`.

    Returns the best (W, coverage, radius monotonicity, arm fraction) tuple and
    aggregate statistics over the winding-capable centres (robustness).
    """
    if not paths:
        return {}
    ordered = sorted(paths, key=lambda p: -len(p))[:max(1, int(max_paths))]
    cands = []
    for c in centers:
        cov = angular_coverage(ordered, c, 24)
        if cov < min_coverage:
            continue
        best_local = None
        for p in ordered:
            d = winding_of_path(p, c, size)
            if d is None:
                continue
            if best_local is None or d["abs_W"] > best_local[0]["abs_W"]:
                best_local = (d, p)
        if best_local is None:
            continue
        d, p = best_local
        cands.append({"cov": cov, **d, "cy": c[0], "cx": c[1], "plen": len(p)})
    if not cands:
        return {}
    df = sorted(cands, key=lambda r: r["abs_W"])
    best = df[-1]
    Ws = np.array([c["abs_W"] for c in cands])
    covs = np.array([c["cov"] for c in cands])
    return {
        "winding_abs_W": float(best["abs_W"]),
        "winding_signed_W": float(best["W"]),
        "winding_total_abs": float(best["total_abs"]),
        "winding_arm_frac": float(best["arm_frac"]),
        "winding_radius_spearman": float(best["radius_spearman"]),
        "winding_end_to_start": float(best["end_to_start"]),
        "winding_radius_cv": float(best["radius_cv"]),
        "winding_center_y": float(best["cy"]),
        "winding_center_x": float(best["cx"]),
        "winding_path_len": float(best["plen"]),
        "winding_coverage": float(best["cov"]),
        "winding_coverage_max": float(covs.max()),
        "winding_M2": float((best["cov"] ** 2) * best["abs_W"]),          # coverage-weighted winding
        "winding_W_x_cov": float(best["cov"] * best["abs_W"]),
        "winding_W_stability": float(1.0 - Ws.std() / (Ws.mean() + 1e-9)),
        "winding_frac_centers_wrapping": float((Ws >= 0.75).mean()),
        "winding_turns": float(best["abs_W"]),
    }


def winding_response_map(skeleton: np.ndarray, shape: Tuple[int, int], grid: int = 12,
                         min_arm_px: int = 25) -> np.ndarray:
    """Winding response over a grid of candidate centres covering the whole image.

    For each candidate centre the maximum |W| over connected skeleton paths that
    are long enough is stored; the map is then upsampled bilinearly.
    """
    from scipy.ndimage import zoom
    from skimage.measure import label

    h, w = shape
    resp = np.zeros((grid, grid), np.float32)
    ys = np.linspace(0.05 * h, 0.95 * h, grid)
    xs = np.linspace(0.05 * w, 0.95 * w, grid)
    # collect skeleton pixels per connected component once
    comp = label(skeleton, connectivity=2)
    comps = []
    for cid in range(1, comp.max() + 1):
        pts = np.argwhere(comp == cid)
        if len(pts) < min_arm_px:
            continue
        comps.append(pts)
    if not comps:
        return np.zeros(shape, np.float32)
    from .skeleton_extractor import _adjacency, _trace_paths

    paths_per_comp = []
    for pts in comps:
        sub = np.zeros_like(skeleton, bool)
        sub[pts[:, 0], pts[:, 1]] = True
        adj, coords = _adjacency(sub)
        paths, _, _ = _trace_paths(adj, coords)
        paths = [p for p in paths if len(p) >= min_arm_px]
        if paths:
            paths_per_comp.append(paths)
    for i, cy in enumerate(ys):
        for j, cx in enumerate(xs):
            best = 0.0
            for paths in paths_per_comp:
                for p in paths:
                    phi = unwrap_angles(polar_angles(p, (cy, cx)))
                    W = abs(phi[-1] - phi[0]) / (2 * np.pi)
                    best = max(best, W)
            resp[i, j] = best
    zy = h / grid
    zx = w / grid
    up = zoom(resp, (zy, zx), order=1)
    up = up[:h, :w]
    if up.shape != (h, w):
        pad = np.zeros((h, w), np.float32)
        pad[: up.shape[0], : up.shape[1]] = up
        up = pad
    return up.astype(np.float32)
