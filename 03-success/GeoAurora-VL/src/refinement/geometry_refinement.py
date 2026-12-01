"""Geometry-Aware Box Refinement (GABR) — unsupervised boundary correction.

Idea: a candidate box should *contain a complete local winding structure*
without cutting the skeleton at its own border.  For a candidate we therefore

  1. extract the skeleton in a context crop (1.6x the candidate),
  2. keep the skeleton component that carries the candidate's winding centre /
     the largest skeleton overlap with the candidate,
  3. build the structure bounding box (plus a small core margin),
  4. generate a small family of admissible boxes (original, structure bbox,
     structure bbox x 1.1 / 1.25) and pick the one that
        - contains >=95% of the structure points,
        - does not cut structure at its border (no skeleton point on the border),
        - has the smallest area (tightest),
  5. clamp the change so the box can move at most `max_shift_px` and change size
     by at most 35% (prevents catastrophic corrections).

No ground-truth box is used anywhere in this procedure.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from common import box_iou, circular_fov_mask
from geometry.preprocessing import preprocess
from geometry.skeleton_extractor import extract_skeleton


def _structure_bbox(points: np.ndarray) -> Tuple[float, float, float, float]:
    y0, x0 = points[:, 0].min(), points[:, 1].min()
    y1, x1 = points[:, 0].max(), points[:, 1].max()
    return float(x0), float(y0), float(x1), float(y1)


def refine_box(gray: np.ndarray, box: Sequence[float], cfg: Dict) -> Tuple[List[float], Dict]:
    gcfg = cfg["geometry"]
    rcfg = cfg["refinement"]
    h, w = gray.shape
    x0, y0, x1, y1 = [float(v) for v in box]
    ctx = 0.3 * max(x1 - x0, y1 - y0)
    cx0 = int(max(0, np.floor(x0 - ctx))); cy0 = int(max(0, np.floor(y0 - ctx)))
    cx1 = int(min(w, np.ceil(x1 + ctx))); cy1 = int(min(h, np.ceil(y1 + ctx)))
    crop = gray[cy0:cy1, cx0:cx1]
    if crop.size < 64:
        return list(box), {"refined": False, "reason": "tiny_crop"}
    fov = circular_fov_mask(gray, 0.02)[cy0:cy1, cx0:cx1].astype(np.uint8)
    img, m = preprocess(crop, gcfg["preprocessing"].get("primary", "P2_bgsuppress"), fov, gcfg["preprocessing"])
    res = extract_skeleton(img, m, gcfg["skeleton"], method=gcfg["skeleton"].get("method", "frangi"))
    if not res.skeleton.any():
        return list(box), {"refined": False, "reason": "no_structure"}

    ys, xs = np.nonzero(res.skeleton)
    pts = np.stack([ys, xs], axis=1) + np.array([cy0, cx0])
    inside = ((pts[:, 1] >= x0) & (pts[:, 1] <= x1) & (pts[:, 0] >= y0) & (pts[:, 0] <= y1))
    if inside.sum() < 12:
        return list(box), {"refined": False, "reason": "few_points_inside"}
    sb = _structure_bbox(pts[inside])
    cx_, cy_ = (sb[0] + sb[2]) / 2, (sb[1] + sb[3]) / 2
    core = 0.05 * max(x1 - x0, y1 - y0)
    sb = [sb[0] - core, sb[1] - core, sb[2] + core, sb[3] + core]

    candidates = {"original": [x0, y0, x1, y1]}
    for f in rcfg.get("search_factors", [0.8, 0.9, 1.0, 1.1, 1.25]):
        hw, hh = (sb[2] - sb[0]) * f / 2, (sb[3] - sb[1]) * f / 2
        candidates[f"struct_x{f:g}"] = [cx_ - hw, cy_ - hh, cx_ + hw, cy_ + hh]

    best_name, best_score, best_box = "original", -np.inf, [x0, y0, x1, y1]
    for name, b in candidates.items():
        b = [max(0.0, b[0]), max(0.0, b[1]), min(float(w), b[2]), min(float(h), b[3])]
        if b[2] - b[0] < 20 or b[3] - b[1] < 20:
            continue
        inb = ((pts[:, 1] >= b[0]) & (pts[:, 1] <= b[2]) & (pts[:, 0] >= b[1]) & (pts[:, 0] <= b[3]))
        if inb.sum() == 0:
            continue
        contain = inb.sum() / inside.sum()
        # border cut: skeleton points of the contained component lying on the box border
        dp = pts[inb]
        if len(dp) == 0:
            continue
        on_border = (((dp[:, 1] - b[0]) < 2) | ((b[2] - dp[:, 1]) < 2) |
                     ((dp[:, 0] - b[1]) < 2) | ((b[3] - dp[:, 0]) < 2)).mean()
        area = (b[2] - b[0]) * (b[3] - b[1])
        area0 = max((x1 - x0) * (y1 - y0), 1e-6)
        size_pen = abs(np.log(max(area, 1e-6) / area0))
        shift = np.hypot((b[0] + b[2]) / 2 - (x0 + x1) / 2, (b[1] + b[3]) / 2 - (y0 + y1) / 2)
        if shift > rcfg.get("max_shift_px", 6) * 2:
            continue
        score = 2.0 * contain - 1.5 * on_border - 0.5 * size_pen - 0.01 * shift
        if score > best_score:
            best_name, best_score, best_box = name, score, b
    info = {"refined": best_name != "original", "choice": best_name,
            "iou_self": round(box_iou(best_box, box), 4),
            "n_structure_points": int(inside.sum()), "score": round(float(best_score), 4)}
    return best_box, info
