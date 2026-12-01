"""Phase 8 — paper figures (Figure 1–7), PNG + PDF.

Every number in these figures comes from the real experiment artefacts written
by the previous stages (no placeholders, no synthetic values).

Usage: python src/make_figures.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_asi_image, load_config, setup_logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from generate_heatmaps import build_maps, overlay  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "savefig.dpi": 300, "figure.dpi": 120,
})
ST, ME, POOL = "T1_balanced", "C_prototype", "medium"
SCORE_COL = f"D_proto_{ST}"


def save(fig, outdir: Path, name: str):
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig1(outdir: Path, cfg):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_xlim(0, 10.2); ax.set_ylim(0, 6.4); ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3fb", ec="#33507a", fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2, text="", tx=0.0, ty=0.16):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                     lw=1.0, color="#444444", shrinkA=0, shrinkB=0))
        if text:
            ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text, fontsize=6.8,
                    ha="center", color="#333333")

    box(0.3, 4.7, 2.5, 1.0, "ASI full image 440×440\n150 vortex + 204 non-vortex")
    box(3.5, 5.0, 2.3, 0.75, "Ground-truth crop\n(f = 1.0–2.0)  [E2]")
    box(3.5, 3.6, 2.3, 0.85, "Multi-scale sliding windows\n64 / 110 / 176  [E3]")
    box(6.5, 5.0, 2.3, 0.75, "Context window\n(2.0× patch)  [E4]")
    box(0.3, 1.5, 2.5, 1.35, "Text knowledge\nT0 minimal prompt\nT1 v0.1  ·  T2 v0.2 pos.\nT3 v0.2 + hard neg.")
    box(3.5, 1.6, 2.6, 1.0, "Qwen3-VL-Embedding-2B\nL2-normalised 2048-d\n(text ↔ image cosine)")
    box(6.5, 3.6, 2.3, 0.85, "Patch × text\nsimilarity matrix")
    box(9.0, 3.6, 1.1, 0.85, "Region\nscores\nA / B / C", fs=7.5)
    box(9.0, 2.1, 1.1, 0.9, "NMS +\nTop-K\nboxes", fs=7.5)
    box(6.5, 2.0, 2.3, 0.9, "Recall@K · Pointing\nIoU · detection F1")

    arrow(2.8, 5.3, 3.5, 5.35)
    arrow(2.8, 4.85, 3.5, 4.15)
    arrow(5.8, 5.35, 6.5, 5.35, "crop ctx.")
    arrow(5.8, 4.05, 6.5, 4.0, "patch emb.")
    arrow(7.65, 5.0, 7.65, 4.45)
    arrow(3.05, 2.2, 3.5, 2.15, "text emb.", tx=-0.15, ty=0.17)
    arrow(4.8, 2.6, 6.55, 3.6, "cosine", tx=-0.35, ty=-0.1)
    arrow(8.8, 4.02, 9.0, 4.02)
    arrow(9.55, 3.6, 9.55, 3.0)
    arrow(9.0, 2.55, 8.8, 2.45)
    ax.text(5.2, 6.15, "Aurora vortex cross-modal similarity & zero-shot patch localisation protocol",
            ha="center", fontsize=10.5, weight="bold")
    ax.text(0.3, 0.6, "E1 = whole image · E2 = GT crop (diagnostic) · E3 = multi-scale patch "
                      "(no GT box at inference) · E4 = patch + context fusion",
            fontsize=7.5, color="#555555")
    save(fig, outdir, "figure1_framework")


def fig2(outdir: Path, res: Path):
    e1 = res / "E1_full_image"
    M = np.load(e1 / "sim_matrix_T3_texts.npy")
    rows = pd.read_csv(e1 / "sim_matrix_T3_rows.csv")
    cols = pd.read_csv(e1 / "sim_matrix_T3_cols.csv")
    order_pos = np.where(rows["label"].to_numpy() == 1)[0]
    order_neg = np.where(rows["label"].to_numpy() == 0)[0]
    order = np.concatenate([order_pos, order_neg])
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    im = ax.imshow(M[order], aspect="auto", cmap="magma")
    npos = len(order_pos)
    ax.axhline(npos - 0.5, color="cyan", lw=0.8, ls="--")
    lab = [c.replace("T3_", "").replace("_visual", "") for c in cols["text_id"]]
    ax.set_xticks(range(len(lab)))
    ax.set_xticklabels(lab, rotation=90, fontsize=6)
    ax.axvline(11.5, color="cyan", lw=0.8, ls=":")
    ax.set_yticks([npos // 2, npos + (len(order) - npos) // 2])
    ax.set_yticklabels([f"vortex images (n={npos})", f"non-vortex images (n={len(order)-npos})"], fontsize=8)
    ax.set_ylabel("ASI image (grouped by label)")
    ax.text(5.5, -22, "positive_region texts (P01–P12)", ha="center", fontsize=7, color="#0055aa")
    ax.text(15.5, -22, "hard_negative texts (H01–H08)", ha="center", fontsize=7, color="#aa2200")
    ax.set_title("Figure 2 — Cross-modal similarity (whole image × T3 texts)")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="cosine similarity")
    save(fig, outdir, "figure2_similarity_matrix")


def fig3(outdir: Path, res: Path):
    e2 = res / "E2_target_crop"
    cmp = pd.read_csv(e2 / "target_vs_full_comparison.csv")
    crop = pd.read_csv(e2 / "target_crop_similarity.csv")
    neg = crop[(crop["crop_kind"] == "negative_region") & (crop["strategy"] == ST)
               & (crop["aggregation"] == "max") & (crop["score_kind"] == "contrastive")]["score"]
    series, labels = [], []
    series.append(cmp[f"full_{ST}"].dropna()); labels.append("full image")
    for f in ["1.0", "1.25", "1.5", "2.0"]:
        series.append(cmp[f"crop{f}_{ST}"].dropna()); labels.append(f"GT crop ×{f}")
    if f"rand_{ST}" in cmp:
        series.append(cmp[f"rand_{ST}"].dropna()); labels.append("random crop\n(same image)")
    series.append(neg.dropna()); labels.append("non-vortex\nregion crop")
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    bp = ax.boxplot(series, labels=labels, patch_artist=True, widths=0.6, showfliers=False)
    for i, b in enumerate(bp["boxes"]):
        b.set_facecolor("#f7b267" if i < 6 else "#9ecae1")
        b.set_alpha(0.85)
    for i, s in enumerate(series):
        x = np.random.default_rng(0).normal(i + 1, 0.045, len(s))
        ax.plot(x, s, ".", ms=1.2, color="#333333", alpha=0.25)
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_ylabel("contrastive score  D = max$_V$ − max$_N$")
    ax.set_title("Figure 3 — Full image vs target/context crop similarity (T3_balanced)")
    plt.xticks(fontsize=8)
    save(fig, outdir, "figure3_full_vs_crop")


def pick_examples(res: Path) -> tuple[list[str], list[str]]:
    per = pd.read_csv(res / "E3_patch_localization/eval_per_image.csv")
    per = per[(per["strategy"] == ST) & (per["method"] == ME) & (per["pool"] == POOL)]
    per = per.sort_values("best_iou@5")
    good = list(per.tail(4)["image_id"])
    bad = list(per.head(4)["image_id"])
    mid = per[(per["best_iou@5"] > 0.2) & (per["best_iou@5"] < 0.5)]
    return good, bad, list(mid.head(4)["image_id"])


def fig4(outdir: Path, res: Path, cfg, images: list[str], scales=("small", "medium", "large")):
    ann = pd.read_csv(Path(cfg["project"]["root"]) / "data/annotations/annotated_images.csv")
    paths = dict(zip(ann["image_id"], ann["path"]))
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    fig, axes = plt.subplots(len(images), len(scales) + 1, figsize=(3.1 * (len(scales) + 1), 3.1 * len(images)))
    axes = np.atleast_2d(axes)
    # one shared colour range for every scale/image so panels are comparable
    allv = []
    for s in scales:
        df = pd.read_csv(res / f"E3_patch_localization/patch_scores_{s}.csv", usecols=[SCORE_COL])
        allv.append(df[SCORE_COL].to_numpy(float))
    v = np.concatenate(allv)
    vmin, vmax = float(np.nanpercentile(v, 1)), float(np.nanpercentile(v, 99))
    for i, image_id in enumerate(images):
        img = np.asarray(load_asi_image(paths[image_id], to_rgb=False))
        H, W = img.shape
        axes[i, 0].imshow(img, cmap="gray")
        x0, y0, x1, y1 = gt[image_id]
        axes[i, 0].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="lime", lw=1.6))
        axes[i, 0].set_title(f"{image_id}\noriginal + GT", fontsize=7)
        axes[i, 0].set_xticks([]); axes[i, 0].set_yticks([])
        for j, s in enumerate(scales):
            df = pd.read_csv(res / f"E3_patch_localization/patch_scores_{s}.csv")
            sub = df[df["image_id"] == image_id]
            m, c = build_maps(sub, W, H, SCORE_COL, "mean")
            im = axes[i, j + 1].imshow(m, cmap="inferno", vmin=vmin, vmax=vmax)
            axes[i, j + 1].set_title(f"{s} ({int(sub['patch_size'].iloc[0])}px)", fontsize=7)
            axes[i, j + 1].set_xticks([]); axes[i, j + 1].set_yticks([])
            plt.colorbar(im, ax=axes[i, j + 1], fraction=0.046, pad=0.02)
    fig.suptitle(f"Figure 4 — Multi-scale patch similarity maps (mean aggregation, shared colour scale, "
                 f"{SCORE_COL})", fontsize=9)
    plt.tight_layout()
    save(fig, outdir, "figure4_multiscale_maps")


def fig5(outdir: Path, res: Path, cfg, images: list[str]):
    ann = pd.read_csv(Path(cfg["project"]["root"]) / "data/annotations/annotated_images.csv")
    paths = dict(zip(ann["image_id"], ann["path"]))
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    preds = pd.read_csv(res / "E3_patch_localization/predictions.csv")
    fig, axes = plt.subplots(len(images), 3, figsize=(9.6, 3.2 * len(images)))
    axes = np.atleast_2d(axes)
    for i, image_id in enumerate(images):
        img = np.asarray(load_asi_image(paths[image_id], to_rgb=False))
        axes[i, 0].imshow(img, cmap="gray")
        x0, y0, x1, y1 = gt[image_id]
        axes[i, 0].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="lime", lw=1.8))
        axes[i, 0].set_title("original + GT", fontsize=8)
        sub = preds[(preds["image_id"] == image_id) & (preds["strategy"] == ST)
                    & (preds["method"] == ME) & (preds["pool"] == POOL)].sort_values("rank")
        axes[i, 1].imshow(img, cmap="gray")
        for _, r in sub.iterrows():
            axes[i, 1].add_patch(Rectangle((r["xmin"], r["ymin"]), r["xmax"] - r["xmin"],
                                           r["ymax"] - r["ymin"], fill=False,
                                           ec="red" if r["rank"] == 1 else "orange", lw=1.6,
                                           ls="-" if r["rank"] == 1 else "--"))
        axes[i, 1].set_title("top-5 predicted boxes", fontsize=8)
        axes[i, 2].imshow(img, cmap="gray")
        axes[i, 2].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="lime", lw=1.8))
        for _, r in sub.iterrows():
            axes[i, 2].add_patch(Rectangle((r["xmin"], r["ymin"]), r["xmax"] - r["xmin"],
                                           r["ymax"] - r["ymin"], fill=False,
                                           ec="red" if r["rank"] == 1 else "orange", lw=1.2,
                                           ls="-" if r["rank"] == 1 else "--"))
        axes[i, 2].set_title("GT (green) vs prediction", fontsize=8)
        for j in range(3):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    fig.suptitle(f"Figure 5 — Zero-shot localisation ({ST} / {ME} / {POOL} pool)", fontsize=10)
    plt.tight_layout()
    save(fig, outdir, "figure5_localization")


def fig6(outdir: Path, res: Path):
    e1 = pd.read_csv(res / "E1_full_image/metrics.csv")
    e2 = pd.read_csv(res / "E2_target_crop/metrics.csv")
    e3 = pd.read_csv(res / "E3_patch_localization/eval_per_config.csv")
    strategies = ["T0", "T1_balanced", "T2_balanced", "T3_balanced"]
    labels = ["T0 Minimal", "T1 v0.1", "T2 v0.2 pos", "T3 v0.2 contrastive"]
    full_auc, crop_auc, loc = [], [], []
    for s in strategies:
        a = e1[(e1["strategy"] == s) & (e1["aggregation"] == "max") & (e1["score_kind"] == "contrastive")]
        full_auc.append(float(a.iloc[0]["test_roc_auc"]) if not a.empty else np.nan)
        b = e2[(e2["strategy"] == s) & (e2["aggregation"] == "max")
               & (np.isclose(e2["crop_factor"].astype(float), 1.0))]
        crop_auc.append(float(b.iloc[0]["test_roc_auc"]) if not b.empty else np.nan)
        e3_strategy = "T2" if s == "T2_balanced" else s  # T2 has no negative bank of its own
        c = e3[(e3["strategy"] == e3_strategy) & (e3["method"] == "B_contrastive_max") & (e3["pool"] == "multi")]
        if c.empty:  # T2 positive-only
            c = e3[(e3["strategy"] == e3_strategy) & (e3["method"] == "A_pos_max") & (e3["pool"] == "multi")]
        loc.append(float(c["recall@5_iou0.3"].iloc[0]) if not c.empty else np.nan)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(strategies)); w = 0.26
    ax.bar(x - w, full_auc, w, label="E1 whole-image ROC-AUC", color="#4c72b0")
    ax.bar(x, crop_auc, w, label="E2 GT-crop ROC-AUC", color="#dd8452")
    ax.bar(x + w, loc, w, label="E3 Recall@5 (IoU 0.3)", color="#55a868")
    for i, v in enumerate(full_auc):
        ax.text(x[i] - w, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
    for i, v in enumerate(crop_auc):
        ax.text(x[i], v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
    for i, v in enumerate(loc):
        ax.text(x[i] + w, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.12); ax.set_ylabel("score")
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=3, frameon=False)
    ax.set_title("Figure 6 — Text knowledge ablation (test split)")
    save(fig, outdir, "figure6_text_ablation")


def fig7(outdir: Path, res: Path, cfg, images: list[str]):
    ann = pd.read_csv(Path(cfg["project"]["root"]) / "data/annotations/annotated_images.csv")
    paths = dict(zip(ann["image_id"], ann["path"]))
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    preds = pd.read_csv(res / "E3_patch_localization/predictions.csv")
    per = pd.read_csv(res / "E3_patch_localization/eval_per_image.csv")
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.4))
    for k, image_id in enumerate(images[:6]):
        ax = axes[k // 3, k % 3]
        img = np.asarray(load_asi_image(paths[image_id], to_rgb=False))
        ax.imshow(img, cmap="gray")
        x0, y0, x1, y1 = gt[image_id]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="lime", lw=1.8))
        sub = preds[(preds["image_id"] == image_id) & (preds["strategy"] == ST)
                    & (preds["method"] == ME) & (preds["pool"] == POOL)].sort_values("rank")
        for _, r in sub.iterrows():
            ax.add_patch(Rectangle((r["xmin"], r["ymin"]), r["xmax"] - r["xmin"], r["ymax"] - r["ymin"],
                                   fill=False, ec="red" if r["rank"] == 1 else "orange", lw=1.3,
                                   ls="-" if r["rank"] == 1 else "--"))
        row = per[(per["image_id"] == image_id) & (per["strategy"] == ST) & (per["method"] == ME)
                  & (per["pool"] == POOL)]
        txt = sub.iloc[0]["best_matching_text_id"] if not sub.empty else ""
        ax.set_title(f"{image_id}\nbest IoU={row['best_iou@5'].iloc[0]:.2f}  top1={txt}", fontsize=6.5)
        ax.set_xticks([]); ax.set_yticks([])
    for k in range(len(images), 6):
        axes[k // 3, k % 3].axis("off")
    fig.suptitle("Figure 7 — Failure cases (green GT, red top-1, orange top-2..5)", fontsize=10)
    plt.tight_layout()
    save(fig, outdir, "figure7_failure_cases")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["project"]["root"])
    log = setup_logging("make_figures", str(root / "reports"))
    res = Path(cfg["paths"]["res_root"])
    outdir = Path(cfg["paths"]["fig_root"]) / "paper_figures"

    fig1(outdir, cfg); log.info("fig1")
    fig2(outdir, res); log.info("fig2")
    fig3(outdir, res); log.info("fig3")
    good, bad, mid = pick_examples(res)
    fig4(outdir, res, cfg, good[:2] + bad[:2]); log.info("fig4")
    fig5(outdir, res, cfg, good[:2] + bad[:2]); log.info("fig5")
    fig6(outdir, res); log.info("fig6")
    fig7(outdir, res, cfg, bad + mid[:3]); log.info("fig7")
    print("MAKE_FIGURES_OK")


if __name__ == "__main__":
    main()

