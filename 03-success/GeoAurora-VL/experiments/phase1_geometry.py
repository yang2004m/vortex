"""Phase 1 — extract AGSE geometry features for the region sets and the patch grids.

Region sets (Phase 2/3 validity experiments)
    gt_crop        150 human-confirmed vortex boxes
    within_random  150 random crops of the *same* vortex images (IoU<0.1 with the box)
    neg_random     204 random crops of non-vortex whole images (size matched to GT boxes)

Patch grids (Phase 4/5/6)
    windows_medium / windows_large / windows_small : every fixed sliding window of the
    previous study, so that semantic and geometry scores are available on the SAME
    candidate set.

Preprocessing ablation: `--variant P0_raw|P1_clahe|P2_bgsuppress|P3_denoise` re-extracts
the region sets under one preprocessing variant (used for the Phase 8 ablation).

Usage:
    python experiments/phase1_geometry.py --sets regions
    python experiments/phase1_geometry.py --sets medium,large
    python experiments/phase1_geometry.py --sets regions --variant P1_clahe
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import save_csv, load_config, load_gray, setup_logging  # noqa: E402
from geometry.geometry_extractor import extract_crop_geometry  # noqa: E402

OUT = ROOT / "results" / "phase1_geometry"
FIG = ROOT / "figures"


def cfg_with_geometry(variant: str | None = None):
    base = load_config("baseline.yaml")
    geo = load_config("geometry.yaml")
    if variant:
        geo["preprocessing"]["primary"] = variant
    base["geometry"] = geo
    return base


def region_manifest(cfg) -> pd.DataFrame:
    base_ann = Path(cfg["paths"]["base_annotations"])
    ann = pd.read_csv(base_ann / "annotated_images.csv")
    neg = pd.read_csv(base_ann / "negative_images.csv")
    rows = []
    for _, r in ann.iterrows():
        x0, y0, x1, y1 = json.loads(r["box_xyxy"])
        rows.append({"item_id": f"gt_{r['image_id']}", "image_id": r["image_id"],
                     "image_path": r["path"], "xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1,
                     "set": "gt_crop"})
    # within-image random crops (same size as the GT box, IoU<0.1)
    rand_idx = pd.read_csv(Path(cfg["paths"]["base_emb_crop"]) / "pos_random_crop_index.csv")
    for _, r in rand_idx.iterrows():
        x0, y0, x1, y1 = json.loads(r["crop_xyxy"])
        path = ann.loc[ann["image_id"] == r["image_id"], "path"].iloc[0]
        rows.append({"item_id": f"wr_{r['image_id']}", "image_id": r["image_id"],
                     "image_path": path, "xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1,
                     "set": "within_random"})
    neg_idx = pd.read_csv(Path(cfg["paths"]["base_emb_crop"]) / "neg_crop_random_index.csv")
    neg_path = dict(zip(neg["image_id"], neg["path"]))
    for _, r in neg_idx.iterrows():
        x0, y0, x1, y1 = json.loads(r["crop_xyxy"])
        rows.append({"item_id": f"nr_{r['image_id']}", "image_id": r["image_id"],
                     "image_path": neg_path[r["image_id"]], "xmin": x0, "ymin": y0,
                     "xmax": x1, "ymax": y1, "set": "neg_random"})
    return pd.DataFrame(rows)


def windows_manifest(cfg, scale: str) -> pd.DataFrame:
    base = Path(cfg["paths"]["base_results"]) / "E3_patch_localization"
    df = pd.read_csv(base / f"patch_scores_{scale}.csv",
                     usecols=["image_id", "patch_id", "xmin", "ymin", "xmax", "ymax", "patch_size", "fov_frac"])
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    neg = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")
    paths = dict(zip(ann["image_id"], ann["path"]))
    paths.update(dict(zip(neg["image_id"], neg["path"])))
    df["image_path"] = df["image_id"].map(paths)
    df["set"] = f"windows_{scale}"
    df["item_id"] = df["patch_id"]
    return df


def extract_frames(cfg, man: pd.DataFrame, log, tag: str) -> pd.DataFrame:
    """Group by image so that each ASI image is decoded only once."""
    rows = []
    t0 = time.perf_counter()
    n_done = 0
    from common import circular_fov_mask

    for image_path, g in man.groupby("image_path", sort=False):
        gray = load_gray(image_path)
        fov = circular_fov_mask(gray, 0.02)
        h, w = gray.shape
        for _, r in g.iterrows():
            x0 = int(max(0, round(r["xmin"]))); y0 = int(max(0, round(r["ymin"])))
            x1 = int(min(w, max(x0 + 8, round(r["xmax"])))); y1 = int(min(h, max(y0 + 8, round(r["ymax"]))))
            crop = gray[y0:y1, x0:x1]
            mask = fov[y0:y1, x0:x1].astype(np.uint8)
            res = extract_crop_geometry(crop, cfg, mask)
            rows.append({"item_id": r["item_id"], "image_id": r["image_id"], "set": r["set"],
                         "xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1, **res.features,
                         "q_g_reason": res.reason})
            n_done += 1
        if n_done % 2000 < len(g):
            el = time.perf_counter() - t0
            log.info("%s: %d/%d  %.1f ms/crop", tag, n_done, len(man), 1000 * el / max(n_done, 1))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="regions")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--limit-images", type=int, default=0)
    args = ap.parse_args()
    cfg = cfg_with_geometry(args.variant)
    log = setup_logging("phase1_geometry", str(cfg["paths"]["out_reports"]))
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.variant}" if args.variant else ""

    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    if "regions" in sets:
        man = region_manifest(cfg)
        log.info("region manifest: %s", man.groupby("set").size().to_dict())
        df = extract_frames(cfg, man, log, "regions")
        save_csv(OUT / f"geometry_features_regions{suffix}.csv", df.to_dict("records"))
        log.info("regions done: %s", df.shape)

    for scale in sets:
        if scale in ("regions",):
            continue
        man = windows_manifest(cfg, scale)
        if args.limit_images:
            keep = man["image_id"].drop_duplicates().head(args.limit_images)
            man = man[man["image_id"].isin(keep)]
        log.info("%s manifest: %d windows over %d images", scale, len(man), man["image_id"].nunique())
        df = extract_frames(cfg, man, log, scale)
        save_csv(OUT / f"geometry_features_{scale}{suffix}.csv", df.to_dict("records"))
        log.info("%s done: %s", scale, df.shape)
    print("PHASE1_OK")


if __name__ == "__main__":
    main()
