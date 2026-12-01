"""Phase 5d — patch-score heat maps.

Each sliding-window score is splatted back to original-image coordinates and
aggregated over the overlapping windows with two rules:

    mean  : sum(score) / count        (unbiased, penalises low coverage)
    max   : maximum score per pixel   (favours any single high response)

A coverage map (how many patches touch each pixel) is always produced, because
a raw sum would otherwise create spurious hot spots where coverage is denser.

All heat maps share one colour scale across images (robust 1–99 % range of the
score distribution of that scale/method), so panels are visually comparable;
the raw and the normalised version can both be exported.

Outputs
    figures/patch_heatmaps/*.png   showcase panels (original, GT, heat maps,
                                   overlay, top-K boxes)
    results/E3_patch_localization/heatmap_ranges.json

Usage: python src/generate_heatmaps.py [--n 12] [--scales small,medium,large]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_asi_image, load_config, save_json, setup_logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402


def build_maps(df: pd.DataFrame, W: int, H: int, score_col: str, agg: str = "mean"):
    """Return (score_map, coverage_map). Uncovered pixels are NaN."""
    s = np.zeros((H, W), np.float64)
    c = np.zeros((H, W), np.float64)
    for r in df.itertuples():
        x0, y0, x1, y1 = int(r.xmin), int(r.ymin), int(r.xmax), int(r.ymax)
        v = float(getattr(r, score_col))
        if not np.isfinite(v):
            continue
        if agg == "max":
            s[y0:y1, x0:x1] = np.maximum(s[y0:y1, x0:x1], v)
        else:
            s[y0:y1, x0:x1] += v
        c[y0:y1, x0:x1] += 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(c > 0, s / c, np.nan) if agg == "mean" else np.where(c > 0, s, np.nan)
    return m, c


def overlay(img: np.ndarray, score_map: np.ndarray, vmin: float, vmax: float, alpha: float = 0.55):
    base = img.astype(np.float64) / 255.0
    if base.ndim == 2:
        base = np.stack([base] * 3, axis=-1)
    elif base.shape[2] > 3:
        base = base[:, :, :3]
    cmap = plt.get_cmap("inferno")
    norm = np.clip((score_map - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    col = cmap(np.nan_to_num(norm, nan=0.0))[:, :, :3]
    mask = np.isfinite(score_map)[..., None]
    out = np.where(mask, (1 - alpha) * base + alpha * col, base)
    return np.clip(out, 0, 1)


def panel(ax, img, title, box=None, preds=None, score_map=None, vmin=None, vmax=None, cmap="inferno"):
    if score_map is not None:
        im = ax.imshow(score_map, cmap=cmap, vmin=vmin, vmax=vmax)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    else:
        ax.imshow(img, cmap="gray")
    if box is not None:
        x0, y0, x1, y1 = box
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="lime", lw=2.0))
    if preds is not None:
        for i, b in enumerate(preds):
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                   ec="red" if i == 0 else "orange", lw=1.8, ls="-" if i == 0 else "--"))
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=12, help="number of showcase images")
    ap.add_argument("--scales", default="small,medium,large")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["project"]["root"])
    log = setup_logging("generate_heatmaps", str(root / "reports"))
    res = Path(cfg["paths"]["res_root"])
    e3 = res / "E3_patch_localization"
    fig_dir = Path(cfg["paths"]["fig_root"]) / "patch_heatmaps"
    fig_dir.mkdir(parents=True, exist_ok=True)
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    ST, ME = "T3_balanced", "B_contrastive_max"

    ann = pd.read_csv(root / "data/annotations/annotated_images.csv")
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    paths = dict(zip(ann["image_id"], ann["path"]))

    tables, ranges = {}, {}
    for s in scales:
        df = pd.read_csv(e3 / f"patch_scores_{s}.csv")
        tables[s] = df
        col = f"D_max_{ST}"
        v = df[col].to_numpy(float)
        ranges[s] = {"vmin": float(np.nanpercentile(v, 1)), "vmax": float(np.nanpercentile(v, 99)),
                     "col": col}
    save_json(e3 / "heatmap_ranges.json", ranges)

    preds_df = pd.read_csv(e3 / "predictions.csv") if (e3 / "predictions.csv").exists() else pd.DataFrame()
    per_img = pd.read_csv(e3 / "eval_per_image.csv")
    per_img = per_img[(per_img["strategy"] == ST) & (per_img["method"] == ME) & (per_img["pool"] == "multi")]
    per_img = per_img.sort_values("best_iou@5")
    sel_fail = list(per_img.head(args.n // 2)["image_id"])
    sel_ok = list(per_img.tail(args.n - len(sel_fail))["image_id"])
    selected = sel_ok + sel_fail

    for image_id in selected:
        img = np.asarray(load_asi_image(paths[image_id], to_rgb=False))
        H, W = img.shape
        n = len(scales) + 2
        fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.4))
        panel(axes[0], img, f"{image_id}\noriginal + GT box", box=gt[image_id])
        for k, s in enumerate(scales):
            col = f"D_max_{ST}"
            m, c = build_maps(tables[s][tables[s]["image_id"] == image_id], W, H, col, "mean")
            panel(axes[1 + k], img, f"{s} patch D (mean agg)", score_map=m,
                  vmin=ranges[s]["vmin"], vmax=ranges[s]["vmax"])
        # overlay with multi-scale mean heat map
        m_all, c_all = None, None
        for s in scales:
            m, c = build_maps(tables[s][tables[s]["image_id"] == image_id], W, H, f"D_max_{ST}", "mean")
            m_all = m if m_all is None else np.nan_to_num(m_all) + np.nan_to_num(m)
            c_all = c if c_all is None else c_all + c
        with np.errstate(invalid="ignore", divide="ignore"):
            m_comb = np.where(c_all > 0, m_all / np.maximum(c_all / c_all.max(), 1e-9), np.nan)
            m_comb = np.where(c_all > 0, np.nanmean(np.stack([build_maps(
                tables[s][tables[s]["image_id"] == image_id], W, H, f"D_max_{ST}", "mean")[0]
                for s in scales]), axis=0), np.nan)
        vmn = min(ranges[s]["vmin"] for s in scales)
        vmx = max(ranges[s]["vmax"] for s in scales)
        axes[-2].imshow(overlay(img, m_comb, vmn, vmx))
        axes[-2].set_title("multi-scale overlay"); axes[-2].set_xticks([]); axes[-2].set_yticks([])
        pred = []
        if not preds_df.empty:
            sub = preds_df[(preds_df["image_id"] == image_id) & (preds_df["strategy"] == ST)
                           & (preds_df["method"] == ME) & (preds_df["pool"] == "multi")]
            pred = sub[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)[:5]
        panel(axes[-1], img, "GT (green) vs top-5 (red/orange)", box=gt[image_id], preds=pred)
        plt.tight_layout()
        out = fig_dir / f"{image_id}_heatmap.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info("heatmap figure: %s", out.name)
    log.info("done (%d panels)", len(selected))
    print("GENERATE_HEATMAPS_OK")


if __name__ == "__main__":
    main()
