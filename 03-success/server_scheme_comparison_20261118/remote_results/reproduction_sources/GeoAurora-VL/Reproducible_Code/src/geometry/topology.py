"""Skeleton topology descriptors: connectivity, branching, crossing-arc candidates."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy import ndimage


def topology_features(skel, endpoints: List, branch_points: List, paths: List[np.ndarray],
                      size: int, response: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    n_paths = len(paths)
    lengths = np.array([len(p) for p in paths], float) if paths else np.array([0.0])
    out = {
        "topo_n_paths": float(n_paths),
        "topo_n_endpoints": float(len(endpoints)),
        "topo_n_branchpoints": float(len(branch_points)),
        "topo_main_len": float(lengths.max()),
        "topo_total_len": float(lengths.sum()),
        "topo_len_max_over_total": float(lengths.max() / max(lengths.sum(), 1e-9)),
        "topo_branch_len_cv": float(lengths.std() / (lengths.mean() + 1e-9)),
        "topo_skeleton_density": float(skel.sum() / (size * size)),
        "topo_mask_density": float(mask.sum() / (size * size)),
    }
    # crossing-arc candidate: junction with >=4 branches and two nearly straight continuations
    crossing = 0
    if len(branch_points) > 0 and len(paths) > 0:
        for bp in branch_points:
            cnt = 0
            for p in paths:
                if np.min(np.abs(p - np.array(bp)).sum(axis=1)) <= 2:
                    cnt += 1
            if cnt >= 4:
                crossing += 1
    out["topo_crossing_candidates"] = float(crossing)
    # elongation of the structure (second moments)
    if mask.any():
        ys, xs = np.nonzero(mask)
        cov = np.cov(np.stack([ys, xs]))
        ev = np.linalg.eigvalsh(cov)
        out["topo_elongation"] = float(np.sqrt(max(ev[-1], 1e-9) / max(ev[0], 1e-9)))
        out["topo_bbox_fill"] = float(mask.sum() / max((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1), 1))
    else:
        out["topo_elongation"] = 0.0
        out["topo_bbox_fill"] = 0.0
    return out
