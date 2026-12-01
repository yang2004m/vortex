"""Auroral Geometric Structure Encoder (AGSE) — feature extraction orchestrator.

For one candidate region (a box in an ASI image) it returns a flat dict of
interpretable geometry features plus the reliability score q_g:

    struct_*  structure / segmentation statistics
    curv_*    kappa / turning-angle descriptors of the skeleton paths
    wind_*    local winding around candidate centres (see winding.py)
    topo_*    connectivity, branching, crossing-arc candidates
    img_*     image statistics (kept for confound analysis, not used as geometry evidence)
    reliab_*  the individual reliability factors
    q_g       product of the reliability factors, in [0,1]

CLI (manifest mode):
    python src/geometry/geometry_extractor.py --manifest crops.csv --out features.csv
manifest columns: item_id, image_path, xmin, ymin, xmax, ymax
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from common import circular_fov_mask, load_gray, load_config, save_csv, setup_logging  # noqa: E402
from geometry.curvature import aggregate_paths  # noqa: E402
from geometry.preprocessing import preprocess  # noqa: E402
from geometry.reliability import (  # noqa: E402
    continuity_term,
    coverage_term,
    edge_term,
    geometry_reliability,
    route_term,
    snr_term,
    stability_term,
)
from geometry.skeleton_extractor import extract_skeleton, route_agreement  # noqa: E402
from geometry.topology import topology_features  # noqa: E402
from geometry.winding import center_candidates, winding_descriptors  # noqa: E402


@dataclass
class CropGeometry:
    features: Dict[str, float]
    q_g: float
    reason: str
    debug: Dict[str, Any] = field(default_factory=dict)


def _pad_square(gray: np.ndarray, mask: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    h, w = gray.shape
    s = max(h, w)
    gy = np.zeros((s, s), np.float32)
    gm = np.zeros((s, s), np.uint8)
    y0, x0 = (s - h) // 2, (s - w) // 2
    gy[y0:y0 + h, x0:x0 + w] = gray
    if mask is None:
        gm[y0:y0 + h, x0:x0 + w] = 1
    else:
        gm[y0:y0 + h, x0:x0 + w] = (mask > 0.5).astype(np.uint8)
    return gy, gm


def extract_crop_geometry(gray_crop: np.ndarray, cfg: Dict, mask: Optional[np.ndarray] = None,
                          return_debug: bool = False) -> CropGeometry:
    gcfg = cfg["geometry"] if "geometry" in cfg else cfg
    pre_cfg = gcfg["preprocessing"]
    sk_cfg = gcfg["skeleton"]
    cur_cfg = gcfg["curvature"]
    wind_cfg = gcfg["winding"]
    rel_cfg = gcfg["reliability"]
    size = int(sk_cfg.get("working_size", 128))

    gray_sq, mask_sq = _pad_square(gray_crop.astype(np.float32), mask)
    # resample to the working size (isotropic: the crop is square after padding)
    img = cv2.resize(gray_sq, (size, size), interpolation=cv2.INTER_AREA)
    msk = cv2.resize(mask_sq.astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST)

    primary = pre_cfg.get("primary", "P2_bgsuppress")
    img_p, m_p = preprocess(img, primary, msk, pre_cfg)
    img_alt, m_alt = preprocess(img, "P0_raw", msk, pre_cfg)

    routeA = extract_skeleton(img_p, m_p, sk_cfg, method=sk_cfg.get("method", "frangi"))
    routeB = extract_skeleton(img_p, m_p, sk_cfg, method="tophat")
    agree = route_agreement(routeA, routeB, tol=2)

    feats: Dict[str, float] = {}
    feats.update({
        "struct_coverage": routeA.coverage,
        "struct_snr": routeA.snr,
        "struct_continuity": routeA.continuity,
        "struct_n_components": float(routeA.n_components),
        "struct_total_length": routeA.total_length,
        "struct_main_length": routeA.main_length,
        "img_mean": float(img[msk > 0.5].mean()) if (msk > 0.5).any() else 0.0,
        "img_std": float(img[msk > 0.5].std()) if (msk > 0.5).any() else 0.0,
        "img_p95": float(np.percentile(img[msk > 0.5], 95)) if (msk > 0.5).any() else 0.0,
        "struct_edge_frac": 1.0 - edge_term(routeA.skeleton, int(rel_cfg.get("edge_margin_px", 3))),
    })

    if routeA.paths:
        feats.update(aggregate_paths(routeA.paths, size, cur_cfg))
        centers = center_candidates((0, 0, size, size), int(wind_cfg.get("center_grid", 5)))
        feats.update(winding_descriptors(routeA.paths, centers, size, int(wind_cfg.get("max_paths_scored", 5))))
        feats.update(topology_features(routeA.skeleton, routeA.endpoints, routeA.branch_points,
                                       routeA.paths, size, routeA.response, routeA.mask))
    else:
        feats.update({"topo_n_paths": 0.0, "topo_n_endpoints": 0.0, "topo_n_branchpoints": 0.0,
                      "topo_main_len": 0.0, "topo_total_len": 0.0, "topo_len_max_over_total": 0.0,
                      "topo_branch_len_cv": 0.0, "topo_skeleton_density": 0.0,
                      "topo_mask_density": 0.0, "topo_crossing_candidates": 0.0,
                      "topo_elongation": 0.0, "topo_bbox_fill": 0.0})

    # ---- stability across two independent preprocessing variants / thresholds ----
    alt_res = []
    if routeA.paths:      # empty structures are unstable by definition -> skip the cost
        for variant, dq in ((primary, 4), ("P0_raw", -4)):
            v_img, v_mask = preprocess(img, variant, msk, pre_cfg)
            c2 = dict(sk_cfg)
            c2["threshold_percentile"] = int(np.clip(float(sk_cfg.get("threshold_percentile", 92)) + dq, 50, 99))
            r = extract_skeleton(v_img, v_mask, c2, method=sk_cfg.get("method", "frangi"))
            light_cfg = dict(cur_cfg)
            light_cfg["smooth_sigmas"] = [2.0]
            kappa = aggregate_paths(r.paths, size, light_cfg).get("kappa_mean_s2", 0.0) if r.paths else 0.0
            alt_res.append((r.total_length, kappa))
    len_stab = stability_term([a[0] for a in alt_res])
    kap_stab = stability_term([a[1] for a in alt_res])
    factors = {
        "cov": coverage_term(routeA.coverage, rel_cfg),
        "snr": snr_term(routeA.snr, rel_cfg),
        "cont": continuity_term(routeA.continuity, rel_cfg),
        "stab_len": len_stab,
        "stab_kappa": kap_stab,
        "edge": edge_term(routeA.skeleton, int(rel_cfg.get("edge_margin_px", 3))),
        "route": route_term(agree),
    }
    q_g, reason = geometry_reliability(factors, rel_cfg)
    feats.update({f"reliab_{k}": v for k, v in factors.items()})
    feats["reliab_route_agreement"] = float(agree) if np.isfinite(agree) else float("nan")
    feats["q_g"] = q_g
    feats["geom_ok"] = float(q_g >= 0.2 and bool(routeA.paths))

    debug: Dict[str, Any] = {}
    if return_debug:
        debug = {
            "image": img, "mask": msk, "response": routeA.response, "structure": routeA.mask,
            "skeleton": routeA.skeleton, "paths": routeA.paths, "size": size,
            "winding_center": (feats.get("winding_center_y", np.nan), feats.get("winding_center_x", np.nan)),
            "routeB_skeleton": routeB.skeleton, "agreement": agree,
        }
    return CropGeometry(features=feats, q_g=q_g, reason=reason, debug=debug)


def crop_from_box(path: str, box: Sequence[float], fov: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    g = load_gray(path)
    h, w = g.shape
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, max(x0 + 8, x1)), min(h, max(y0 + 8, y1))
    crop = g[y0:y1, x0:x1]
    mask = np.ones_like(crop, np.uint8)
    if fov:
        disk = circular_fov_mask(g, 0.02)
        mask = disk[y0:y1, x0:x1].astype(np.uint8)
    return crop, mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="csv with item_id,image_path,xmin,ymin,xmax,ymax")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="geometry.yaml")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--debug-dir", default="")
    args = ap.parse_args()
    cfg = load_config("baseline.yaml")
    cfg["geometry"] = load_config(args.config)
    log = setup_logging("geometry_extractor", cfg["paths"]["out_reports"])

    import pandas as pd

    man = pd.read_csv(args.manifest)
    if args.limit:
        man = man.head(args.limit)
    rows = []
    t0 = time.perf_counter()
    for i, r in man.iterrows():
        crop, mask = crop_from_box(r["image_path"], [r["xmin"], r["ymin"], r["xmax"], r["ymax"]])
        need_dbg = bool(args.debug_dir) and i < 24
        res = extract_crop_geometry(crop, cfg, mask, return_debug=need_dbg)
        row = {"item_id": r["item_id"], **{k: v for k, v in r.items() if k != "item_id"}, **res.features,
               "q_g_reason": res.reason}
        rows.append(row)
        if need_dbg:
            from visualization.geometry_overlay import save_geometry_panel

            Path(args.debug_dir).mkdir(parents=True, exist_ok=True)
            save_geometry_panel(res.debug, Path(args.debug_dir) / f"{r['item_id']}.png")
        if (i + 1) % 200 == 0:
            el = time.perf_counter() - t0
            log.info("%d/%d  %.1f ms/crop", i + 1, len(man), 1000 * el / (i + 1))
    save_csv(args.out, rows)
    el = time.perf_counter() - t0
    log.info("done: %d crops in %.1fs (%.1f ms/crop)", len(rows), el, 1000 * el / max(len(rows), 1))
    print("GEOMETRY_EXTRACT_OK")


if __name__ == "__main__":
    main()

