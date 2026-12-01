"""Extract AGSE geometry features for the geometry-guided proposals (shardable)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from common import circular_fov_mask, load_config, load_gray, save_csv, setup_logging  # noqa: E402
from geometry.geometry_extractor import extract_crop_geometry  # noqa: E402

OUT = ROOT / "results" / "phase4_proposals"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    cfg = load_config("baseline.yaml")
    cfg["geometry"] = load_config("geometry.yaml")
    log = setup_logging(f"geom_proposals_s{args.shard}", cfg["paths"]["out_reports"])

    props = pd.read_csv(OUT / "proposals_geometry.csv")
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    neg = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")
    paths = dict(zip(ann["image_id"], ann["path"]))
    paths.update(dict(zip(neg["image_id"], neg["path"])))
    images = sorted(props["image_id"].unique())
    images = [im for k, im in enumerate(images) if k % args.nshards == args.shard]
    sub = props[props["image_id"].isin(images)]

    rows = []
    t0 = time.perf_counter()
    n = 0
    for image_id, g in sub.groupby("image_id"):
        gray = load_gray(paths[image_id])
        fov = circular_fov_mask(gray, 0.02)
        h, w = gray.shape
        for _, r in g.iterrows():
            x0 = int(max(0, round(r["xmin"]))); y0 = int(max(0, round(r["ymin"])))
            x1 = int(min(w, max(x0 + 8, round(r["xmax"])))); y1 = int(min(h, max(y0 + 8, round(r["ymax"]))))
            res = extract_crop_geometry(gray[y0:y1, x0:x1], cfg, fov[y0:y1, x0:x1].astype(np.uint8))
            rows.append({"proposal_id": r["proposal_id"], "image_id": image_id, **res.features,
                         "q_g_reason": res.reason})
            n += 1
        if n % 1000 < len(g):
            el = time.perf_counter() - t0
            log.info("%d/%d  %.1f ms/crop", n, len(sub), 1000 * el / max(n, 1))
    out = OUT / f"proposal_geometry_s{args.shard}.csv"
    save_csv(out, rows)
    log.info("shard %d done: %d rows -> %s", args.shard, len(rows), out.name)
    print("PROPOSAL_GEOM_OK", args.shard)


if __name__ == "__main__":
    main()
