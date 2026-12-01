"""Encode morphology-preserving augmented views of the training regions (Phase 5).

Transforms were chosen so that the vortex morphology stays visible:
    hflip      – mirror (orientation is not physical here, ASI has no fixed chirality constraint in the data)
    rot90      – 90° rotation (rotation invariant in the image plane)
    rotm15     – small ±15° rotation
    gamma      – monotone intensity remap (gamma 1.25) — does not change geometry

No cropping / occlusion / elastic deformation is used, because those can destroy
the winding structure that the text describes.

Outputs
    data/embeddings/aug_views.npy, aug_views_index.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "config"))

from v2common import load_config, save_csv, setup_logger  # noqa: E402

OUT = ROOT / "data" / "embeddings"


def crop_gray(path: str, box) -> np.ndarray:
    v1_src = Path(__file__).resolve().parents[2]
    from common import load_gray  # v1 common

    g = load_gray(path)
    h, w = g.shape
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, max(x1, x0 + 8)), min(h, max(y1, y0 + 8))
    return g[y0:y1, x0:x1]


def transform(g: np.ndarray, name: str, gamma: float) -> np.ndarray:
    if name == "hflip":
        return np.ascontiguousarray(g[:, ::-1])
    if name == "rot90":
        return np.ascontiguousarray(np.rot90(g, 1))
    if name == "rot_minus90":
        return np.ascontiguousarray(np.rot90(g, -1))
    if name == "rot_minus15":
        im = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8))
        return np.asarray(im.rotate(-15, resample=Image.BILINEAR, fillcolor=0.0), dtype=np.float32)
    if name == "gamma":
        x = g / 255.0
        return (np.power(np.clip(x, 0, 1), gamma) * 255.0).astype(np.float32)
    raise ValueError(name)


def to_rgb_batch(crops):
    out = []
    for g in crops:
        rgb = np.repeat(np.clip(g, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
        out.append(Image.fromarray(rgb))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logger("encode_augment", ROOT / "reports")
    OUT.mkdir(parents=True, exist_ok=True)
    regions = pd.read_csv(ROOT / "data/regions/regions.csv")
    sel = regions[((regions.role == "positive") & (regions.factor == 1.0)) |
                  ((regions.role == "negative") & (regions.hard_negative == 1))].copy()
    log.info("encoding %d regions x %d views", len(sel), len(cfg["augment"]["transforms"]))

    v1_src = Path(cfg["project"]["v1_project"]) / "src"
    if str(v1_src) not in sys.path:
        sys.path.insert(0, str(v1_src))
    from semantic.qwen_encoder import get_encoder  # type: ignore

    enc = get_encoder(cfg)
    embs, metas = [], []
    t0 = time.perf_counter()
    for _, r in sel.iterrows():
        g = crop_gray(r["image_path"], eval(r["crop_xyxy"]))
        views, names = [], []
        for t in cfg["augment"]["transforms"]:
            views.append(transform(g, t, float(cfg["augment"]["gamma"])))
            names.append(t)
        imgs = to_rgb_batch(views)
        e = enc.encode_images(imgs, batch_size=args.batch, kind="aug_views")
        embs.append(e)
        for j, t in enumerate(names):
            metas.append({"region_id": r["region_id"], "image_id": r["image_id"], "role": r["role"],
                          "label": r["label"], "view": j, "transform": t,
                          "hard_negative": int(r["hard_negative"]), "split": r["split"]})
        if len(metas) % 400 == 0:
            log.info("%d views, %.0f crops/s", len(metas), len(metas) / max(time.perf_counter() - t0, 1e-6))
    e = np.vstack(embs).astype(np.float32)
    np.save(OUT / "aug_views.npy", e)
    save_csv(OUT / "aug_views_index.csv", metas)
    log.info("saved %s in %.1f s", e.shape, time.perf_counter() - t0)
    print("ENCODE_AUGMENT_OK")


if __name__ == "__main__":
    main()

