"""Cache per-window pixel statistics for the v2 baselines.

For every candidate window (same set as the adapter evaluation) store:
    brightness  – mean intensity
    contrast    – standard deviation
    thumb       – 12×12 grayscale thumbnail (for the simple visual classifier)

Outputs
    data/embeddings/window_pixels.npz  (brightness, contrast, thumb, row index)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from common import load_gray  # noqa: E402  (v1)
from eval.localize import load_candidates  # noqa: E402
from v2common import load_config, setup_logger  # noqa: E402

OUT = ROOT / "data" / "embeddings"


def main() -> None:
    cfg = load_config()
    log = setup_logger("window_pixels", ROOT / "reports")
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    neg = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")
    paths = dict(zip(ann["image_id"], ann["path"]))
    paths.update(dict(zip(neg["image_id"], neg["path"])))
    split = pd.read_csv(cfg["paths"]["v1_splits"])
    smap = dict(zip(split["image_id"], split["split"]))
    table = load_candidates(cfg, smap)
    idx = table.idx
    bright = np.zeros(len(idx), np.float32)
    contrast = np.zeros(len(idx), np.float32)
    thumb = np.zeros((len(idx), 12, 12), np.float32)
    for k, (image_id, g) in enumerate(idx.groupby("image_id")):
        gray = load_gray(paths[image_id])
        for _, r in g.iterrows():
            x0, y0, x1, y1 = int(r["xmin"]), int(r["ymin"]), int(r["xmax"]), int(r["ymax"])
            c = gray[y0:y1, x0:x1]
            if c.size == 0:
                continue
            bright[r["row"]] = float(c.mean())
            contrast[r["row"]] = float(c.std())
            thumb[r["row"]] = cv2.resize(c, (12, 12), interpolation=cv2.INTER_AREA) / 255.0
        if (k + 1) % 50 == 0:
            log.info("%d/%d images", k + 1, idx["image_id"].nunique())
    np.savez_compressed(OUT / "window_pixels.npz", brightness=bright, contrast=contrast,
                        thumb=thumb.astype(np.float16), patch_id=idx["patch_id"].to_numpy())
    log.info("saved window pixels: %d windows", len(idx))
    print("WINDOW_PIXELS_OK")


if __name__ == "__main__":
    main()

