"""Render D8 top-5 boxes and candidate-score heatmaps for the audited images."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecpr_utils.common import P  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from data.candidates import topk_boxes  # noqa: E402
from models.d8 import D8Scorer  # noqa: E402


def heatmap(boxes, scores, shape, sigma_scale=0.35):
    H, W = shape
    m = np.zeros((H, W), np.float32)
    s = np.asarray(scores, float)
    w = np.exp((s - s.max()) / max(np.std(s), 1e-6))
    yy, xx = np.mgrid[0:H, 0:W]
    for b, ww in zip(boxes, w):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        sx = max((b[2] - b[0]) * sigma_scale, 8)
        sy = max((b[3] - b[1]) * sigma_scale, 8)
        m += ww * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    if m.max() > 0:
        m /= m.max()
    return gaussian_filter(m, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    p = P()
    out = Path(args.out) if args.out else (ROOT / "predictions/visualizations/audited")
    out.mkdir(parents=True, exist_ok=True)
    data = load_bundle(with_candidates=True)
    folds = data.folds_df
    scorers = {f: D8Scorer(f, 0) for f in range(5)}
    imgs = list(data.candidates.images())
    if args.limit:
        imgs = imgs[: args.limit]
    for n, iid in enumerate(imgs, 1):
        rows = data.candidates.rows(iid)
        if len(rows) == 0 or iid not in data.man.image_id.values:
            continue
        fold = int(folds[folds.image_id == iid].outer_fold.iloc[0])
        boxes = data.candidates.idx.iloc[rows][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        scores = scorers[fold].score(data.candidates.emb[rows])
        bx, sc = topk_boxes(boxes, scores, k=5, iou=0.3)
        img = np.asarray(Image.open(p["images"] / f"{iid}.jpg").convert("RGB"))
        H = heatmap(boxes, scores, img.shape[:2])
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(img)
        ax.imshow(H, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        for rank, (b, s) in enumerate(zip(bx, sc), 1):
            ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                           fill=False, ec="#ff1a1a", lw=1.8))
            ax.text(b[0], max(0, b[1] - 4), f"#{rank} {s:.2f}", color="white", fontsize=7,
                    bbox=dict(facecolor="#ff1a1a", alpha=0.8, pad=1))
        if iid in data.gt:
            for g in data.gt[iid]:
                ax.add_patch(patches.Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1],
                                               fill=False, ec="#00ff66", lw=1.5, ls="--"))
        ax.set_title(f"{iid}  D8 top-5 + score heatmap", fontsize=8)
        ax.axis("off")
        fig.tight_layout(pad=0.2)
        fig.savefig(out / f"{iid}.png", dpi=120)
        plt.close(fig)
        if n % 50 == 0:
            print(n, flush=True)
    # contact sheet of first 12 positive examples
    pos = [i for i in imgs if i in data.gt][:12]
    if pos:
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        for ax, iid in zip(axes.ravel(), pos):
            ax.imshow(Image.open(out / f"{iid}.png"))
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "_contact_sheet.png", dpi=110)
        plt.close(fig)
    print("VIZ_OK", len(imgs))


if __name__ == "__main__":
    main()
