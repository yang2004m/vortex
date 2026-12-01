"""Encode the sliding-window patches of ALL non-vortex images (for the rejection test).

v1 already cached windows for 60 negatives; the remaining 144 images are encoded
here so that image-level FPR can be measured on every negative image of the test
split (not a 60/204 subset). Embeddings are cached by content hash, so this is
resumable and never recomputes existing crops.

Usage: python src/data/encode_negatives.py [--limit N]
Output: data/embeddings/neg_windows_{scale}.npy + _index.csv (merged cache)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "config"))

from v2common import load_config, load_annotations, save_csv, setup_logger  # noqa: E402
from proposals.sliding_windows import sliding_windows  # noqa: E402

OUT = ROOT / "data" / "embeddings"


def get_encoder(cfg):
    v1_src = Path(cfg["project"]["v1_project"]) / "src"
    if str(v1_src) not in sys.path:
        sys.path.insert(0, str(v1_src))
    from semantic.qwen_encoder import get_encoder as _get  # type: ignore

    # qwen_encoder expects keys project.baseline_project and paths.cache
    return _get(cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logger("encode_negatives", Path(cfg["project"]["v1_project"]) / "reports")
    OUT.mkdir(parents=True, exist_ok=True)

    # which negative images already have cached windows?
    base = Path(cfg["paths"]["base_emb"]) / "patches"
    have = set(pd.read_csv(base / "patches_medium_index.csv")["image_id"].unique())
    ann, neg = load_annotations(cfg)
    todo = [i for i in neg["image_id"] if i not in have]
    if args.limit:
        todo = todo[: args.limit]
    log.info("negative images without window embeddings: %d", len(todo))
    if not todo:
        print("NOTHING_TO_DO")
        return

    paths = dict(zip(neg["image_id"], neg["path"]))
    scales = {"small": (64, 32), "medium": (110, 55), "large": (176, 88)}
    from common import circular_fov_mask, load_gray  # v1 common

    enc = get_encoder(cfg)
    t0 = time.perf_counter()
    for si, image_id in enumerate(todo, start=1):
        g = load_gray(paths[image_id])
        h, w = g.shape
        fov = circular_fov_mask(g, 0.02)
        crops, metas = [], []
        for scale, (size, stride) in scales.items():
            for k, (x0, y0, x1, y1) in enumerate(sliding_windows(w, h, size, stride)):
                sub = fov[y0:y1, x0:x1]
                frac = float(sub.mean()) if sub.size else 0.0
                if frac < 0.05:
                    continue
                crops.append(g[y0:y1, x0:x1])
                metas.append({"image_id": image_id, "label": 0, "set": "negative",
                              "patch_id": f"{image_id}_{scale}_{k:03d}", "scale": scale,
                              "patch_size": size, "stride": stride,
                              "xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1,
                              "fov_frac": round(frac, 4)})
        from semantic.qwen_encoder import crop_images
        imgs = crop_images([paths[image_id]] * len(crops), [[m["xmin"], m["ymin"], m["xmax"], m["ymax"]] for m in metas]) if crops else []
        if imgs:
            e = enc.encode_images(imgs, batch_size=args.batch, kind="neg_windows")
            per_scale = {}
            for m, vec in zip(metas, e):
                per_scale.setdefault(m["scale"], []).append((m, vec))
            for scale, items in per_scale.items():
                f_e = OUT / f"neg_windows_{scale}.npy"
                f_i = OUT / f"neg_windows_{scale}_index.csv"
                old = np.load(f_e) if f_e.exists() else np.zeros((0, e.shape[1]), np.float32)
                old_idx = pd.read_csv(f_i).to_dict("records") if f_i.exists() else []
                new = np.stack([v for _, v in items]).astype(np.float32)
                np.save(f_e, np.vstack([old, new]))
                save_csv(f_i, old_idx + [m for m, _ in items])
        if si % 10 == 0:
            el = time.perf_counter() - t0
            log.info("%d/%d images, %.1f s/image", si, len(todo), el / si)
    log.info("done in %.1f s", time.perf_counter() - t0)
    print("ENCODE_NEGATIVES_OK")


if __name__ == "__main__":
    main()

