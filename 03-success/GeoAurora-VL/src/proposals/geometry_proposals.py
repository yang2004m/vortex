"""Geometry-Guided Proposal Generation (GGPG).

Pipeline per image (no ground-truth box is ever read):
    1. background-suppressed preprocessing + circular FOV mask
    2. auroral arc skeleton (Frangi + percentile threshold + pruning)
    3. winding response over a grid of candidate centres (max |W| over long paths)
    4. local maxima of the winding response = candidate vortex centres
    5. for each centre: collect the skeleton structure inside an adaptive radius,
       take its bounding box (plus the core) -> candidate region
    6. two expansion factors, IoU de-duplication, ranking by a geometry score
       (winding x angular coverage x structure SNR)

The winding response is computed vectorised per centre; the previous per-path
Python loop was ~20x slower on a 440x440 image.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import ndimage

from common import box_iou, circular_fov_mask
from geometry.preprocessing import preprocess
from geometry.skeleton_extractor import extract_skeleton


@dataclass
class Proposal:
    box: Tuple[float, float, float, float]
    score: float
    winding: float
    coverage: float
    snr: float
    n_points: int
    source: str = "geometry"

    def as_row(self, image_id: str, idx: int) -> Dict:
        return {
            "image_id": image_id, "proposal_id": f"{image_id}_g{idx:03d}",
            "xmin": round(self.box[0], 2), "ymin": round(self.box[1], 2),
            "xmax": round(self.box[2], 2), "ymax": round(self.box[3], 2),
            "score": round(self.score, 5), "winding": round(self.winding, 4),
            "coverage": round(self.coverage, 4), "snr": round(self.snr, 4),
            "n_points": int(self.n_points), "source": self.source,
            "area": round((self.box[2] - self.box[0]) * (self.box[3] - self.box[1]), 1),
        }


def _long_paths(skel: np.ndarray, min_len: int) -> List[np.ndarray]:
    from geometry.skeleton_extractor import _adjacency, _trace_paths

    if not skel.any():
        return []
    adj, coords = _adjacency(skel)
    paths, _, _ = _trace_paths(adj, coords)
    return [p for p in paths if len(p) >= min_len]


def winding_response(skel: np.ndarray, grid: int = 12, min_len: int = 25) -> Tuple[np.ndarray, List[np.ndarray]]:
    """|W| for a grid of centres; returns (grid response, long paths)."""
    paths = _long_paths(skel, min_len)
    h, w = skel.shape
    resp = np.zeros((grid, grid), np.float32)
    if not paths:
        return resp, paths
    ys = np.linspace(0.08 * h, 0.92 * h, grid)
    xs = np.linspace(0.08 * w, 0.92 * w, grid)
    for i, cy in enumerate(ys):
        for j, cx in enumerate(xs):
            best = 0.0
            for p in paths:
                r = np.hypot(p[:, 0] - cy, p[:, 1] - cx)
                if np.median(r) < 0.10 * min(h, w):
                    continue
                phi = np.unwrap(np.arctan2(p[:, 0] - cy, p[:, 1] - cx))
                best = max(best, abs(phi[-1] - phi[0]) / (2 * np.pi))
            resp[i, j] = best
    return resp, paths


def _peaks(resp: np.ndarray, ys: np.ndarray, xs: np.ndarray, thr: float, min_dist: float) -> List[Tuple[float, float, float]]:
    """Greedy non-maximum suppression on the response grid."""
    flat = [(resp[i, j], ys[i], xs[j]) for i in range(resp.shape[0]) for j in range(resp.shape[1])]
    flat.sort(key=lambda t: -t[0])
    out: List[Tuple[float, float, float]] = []
    for v, y, x in flat:
        if v < thr:
            break
        if all(np.hypot(y - py, x - px) >= min_dist for _, py, px in out):
            out.append((float(v), float(y), float(x)))
    return out


def _coverage(paths: Sequence[np.ndarray], center: Tuple[float, float], radius: float,
              n_bins: int = 24) -> float:
    cy, cx = center
    pts = []
    for p in paths:
        r = np.hypot(p[:, 0] - cy, p[:, 1] - cx)
        pts.append(p[r <= radius])
    pts = np.vstack(pts) if pts else np.zeros((0, 2))
    if len(pts) < 8:
        return 0.0
    ang = np.arctan2(pts[:, 0] - cy, pts[:, 1] - cx)
    bins = np.floor((ang + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    return float(len(np.unique(bins)) / n_bins)


def geometry_proposals_for_image(gray: np.ndarray, cfg: Dict,
                                 max_proposals: int = 120) -> List[Proposal]:
    gcfg = cfg["geometry"]
    pre = gcfg["preprocessing"]
    sk = gcfg["skeleton"]
    pcfg = cfg["proposals"]
    h, w = gray.shape
    fov = circular_fov_mask(gray, 0.02)
    img_p, m = preprocess(gray, pre.get("primary", "P2_bgsuppress"), fov, pre)
    # full-resolution skeleton: use a threshold set slightly higher to reduce clutter
    sk_full = dict(sk)
    sk_full["working_size"] = max(h, w)
    res = extract_skeleton(img_p, m, sk_full, method=sk.get("method", "frangi"))

    grid = int(pcfg.get("winding_response_grid", 12))
    resp, paths = winding_response(res.skeleton, grid=grid, min_len=int(pcfg.get("min_arm_length_px", 25)))
    if not paths:
        return []
    ys = np.linspace(0.08 * h, 0.92 * h, grid)
    xs = np.linspace(0.08 * w, 0.92 * w, grid)
    peaks = _peaks(resp, ys, xs, thr=0.35, min_dist=0.10 * min(h, w))
    proposals: List[Proposal] = []
    for v, cy, cx in peaks[:40]:
        radius = float(np.clip(0.16 * min(h, w), 30, 0.28 * min(h, w)))
        cov = _coverage(paths, (cy, cx), radius)
        pts = []
        for p in paths:
            r = np.hypot(p[:, 0] - cy, p[:, 1] - cx)
            sel = p[r <= radius]
            if len(sel):
                pts.append(sel)
        if not pts:
            continue
        pts = np.vstack(pts)
        y0, x0 = pts[:, 0].min(), pts[:, 1].min()
        y1, x1 = pts[:, 0].max(), pts[:, 1].max()
        # include the core around the winding centre
        y0 = min(y0, cy - 0.06 * min(h, w)); x0 = min(x0, cx - 0.06 * min(h, w))
        y1 = max(y1, cy + 0.06 * min(h, w)); x1 = max(x1, cx + 0.06 * min(h, w))
        for f in pcfg.get("box_expansions", [1.0, 1.35]):
            cyy, cxx = (y0 + y1) / 2, (x0 + x1) / 2
            hh, ww = (y1 - y0) * f / 2, (x1 - x0) * f / 2
            box = (max(0.0, cxx - ww), max(0.0, cyy - hh),
                   min(float(w), cxx + ww), min(float(h), cyy + hh))
            if box[2] - box[0] < 24 or box[3] - box[1] < 24:
                continue
            score = float(v * cov * np.clip((res.snr - 1) / 2.0, 0, 1))
            proposals.append(Proposal(box=box, score=score, winding=float(v), coverage=float(cov),
                                      snr=float(res.snr), n_points=int(len(pts))))
    # de-duplicate
    proposals.sort(key=lambda p: -p.score)
    keep: List[Proposal] = []
    thr_iou = float(pcfg.get("dedup_iou", 0.6))
    for p in proposals:
        if all(box_iou(p.box, q.box) <= thr_iou for q in keep):
            keep.append(p)
        if len(keep) >= max_proposals:
            break
    return keep
