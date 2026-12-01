"""Extract AGSE geometry features for candidate windows that have no cached table,
using GeoAurora-VL's own extractor (CPU only, no GPU, no torch).

Why this exists
---------------
GeoAurora-VL cached AGSE features only for the 210 images of its own manifest
(150 GT images + 60 negative images, `results/phase1_geometry/geometry_features_{small,medium,large}.csv`).
The unified candidate table of `predict_boxes_all_schemes` covers 354 images
(the same 210 plus 144 further negative images that only exist in the shared
`neg_windows_*` embedding cache), and Set B adds 8 never-encoded images.
To score *every* image with the scheme's geometry branch we must compute the
missing features exactly as the scheme does: PIL/cv2 + skimage on the pixels,
one crop per candidate window, `extract_crop_geometry` unchanged.

This script is a thin driver: it only reads images, crops windows and calls the
project's own `extract_crop_geometry`.  `--verify N` recomputes the features of
N already-cached images and prints |new - cached| (the cache stores 6
significant digits, so ~5e-4 is the expected floor).

Parallelism: the sandbox forbids multiprocessing (named pipes), so the work is
split with `--shard k --nshards n`; the caller launches n independent processes.

Usage
-----
    python geo_neg_extract.py --verify 2
    python geo_neg_extract.py --set A --shard 0 --nshards 6
    python geo_neg_extract.py --set B --shard 0 --nshards 2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/predict_boxes_all_schemes")
GEO_ROOT = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/GeoAurora-VL")
sys.path.insert(0, str(GEO_ROOT / "src"))
sys.path.insert(0, str(WORK / "code"))

import common_io as cio  # noqa: E402

from common import circular_fov_mask, load_config, load_gray  # noqa: E402
from geometry.geometry_extractor import extract_crop_geometry  # noqa: E402

GEO_CSV = GEO_ROOT / "results" / "phase1_geometry"
CACHE = WORK / "cache"


def _cfg():
    cfg = load_config("baseline.yaml")
    cfg["geometry"] = load_config("geometry.yaml")
    return cfg


def cached_features() -> pd.DataFrame:
    parts = []
    for s in ("small", "medium", "large"):
        d = pd.read_csv(GEO_CSV / f"geometry_features_{s}.csv")
        d["scale"] = s
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def extract_image(image_id: str, rows: pd.DataFrame, image_path: str, cfg) -> list[dict]:
    g = load_gray(image_path)
    h, w = g.shape
    disk = circular_fov_mask(g, 0.02)
    out = []
    for r in rows.itertuples():
        x0, y0, x1, y1 = (int(round(v)) for v in (r.xmin, r.ymin, r.xmax, r.ymax))
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, max(x0 + 8, x1)), min(h, max(y0 + 8, y1))
        crop = g[y0:y1, x0:x1]
        mask = disk[y0:y1, x0:x1].astype(np.uint8)
        res = extract_crop_geometry(crop, cfg, mask)
        out.append({"item_id": r.patch_id, "image_id": image_id,
                    "xmin": r.xmin, "ymin": r.ymin, "xmax": r.xmax, "ymax": r.ymax,
                    "scale": r.scale, **res.features, "q_g_reason": res.reason})
    return out


def todo_table(which: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(windows index, image table) for the requested set."""
    if which == "A":
        idx, _ = cio.load_candidates()
        have = set(cached_features()["image_id"].astype(str))
        need = sorted(set(idx["image_id"].astype(str)) - have)
        imgs = cio.load_images("A").set_index("image_id")
        return idx, pd.DataFrame({"image_id": need, "path": [imgs.loc[i, "path"] for i in need]})
    idx = pd.read_csv(WORK / "data" / "setB_windows_index.csv")
    imgs = pd.read_csv(WORK / "data" / "images_B.csv")
    imgs["image_id"] = imgs["image_id"].astype(str)
    return idx, imgs[["image_id", "path"]].reset_index(drop=True)


def verify(n: int = 2) -> None:
    geo = cached_features()
    idx, _ = cio.load_candidates()
    imgs = cio.load_images("A").set_index("image_id")
    have = sorted(set(geo["image_id"].astype(str)) & set(idx["image_id"].astype(str)))
    rows_all = []
    for image_id in have[:n]:
        sub = idx[idx["image_id"] == image_id]
        rows_all.extend(extract_image(image_id, sub, imgs.loc[image_id, "path"], _cfg()))
    mine = pd.DataFrame(rows_all)
    ref = geo[geo["image_id"].isin(mine["image_id"])]
    num = [c for c in ref.columns if c not in
           ("item_id", "image_id", "set", "xmin", "ymin", "xmax", "ymax", "q_g_reason", "scale")]
    m = mine.merge(ref, on="item_id", suffixes=("_new", "_cached"))
    print(f"verify: {len(m)} windows matched by item_id over {mine['image_id'].nunique()} images")
    worst = {}
    for c in num:
        a = m[f"{c}_new"].to_numpy(float)
        b = m[f"{c}_cached"].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        d = np.abs(a[ok] - b[ok])
        worst[c] = float(d.max()) if d.size else float("nan")
    s = pd.Series(worst).sort_values(ascending=False)
    print("max |new - cached| over all geometry features:")
    print(s.head(10).to_string())
    print(f"features with max|delta| <= 1e-6 : {int((s <= 1e-6).sum())}/{len(s)}")
    print(f"features with max|delta| <= 1e-3 : {int((s <= 1e-3).sum())}/{len(s)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", type=int, default=0)
    ap.add_argument("--set", dest="which", default="A", choices=["A", "B"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    if args.verify:
        verify(args.verify)
        return

    import cv2
    cv2.setNumThreads(1)

    idx, todo = todo_table(args.which)
    mine = todo.iloc[args.shard::args.nshards].reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    out_path = CACHE / f"geo_{args.which}_shard{args.shard}of{args.nshards}.csv"
    print(f"set {args.which}: {len(todo)} images, shard {args.shard}/{args.nshards} -> {len(mine)} images",
          flush=True)
    rows, t0 = [], time.perf_counter()
    for k, r in mine.iterrows():
        sub = idx[idx["image_id"].astype(str) == str(r["image_id"])]
        if sub.empty:
            continue
        rows.extend(extract_image(str(r["image_id"]), sub, r["path"], _cfg()))
        if (k + 1) % 5 == 0:
            el = time.perf_counter() - t0
            print(f"  {k+1}/{len(mine)} images  {el/(k+1):.1f}s/img  {1000*el/len(rows):.0f}ms/window",
                  flush=True)
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"WROTE {out_path} ({len(rows)} windows, {pd.DataFrame(rows)['image_id'].nunique()} images, "
          f"{time.perf_counter()-t0:.0f}s)")


if __name__ == "__main__":
    main()
