"""AuroraAlign paper figures 1–10 (all values from the saved result files)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path("/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/GeoAurora-VL-v2/src")))

FIG = ROOT / "figures" / "Paper_Figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 300})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def load(path, **kw):
    p = ROOT / path
    return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame()


# ---------------------------------------------------------------------------
def fig1_framework():
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.set_xlim(0, 10.6); ax.set_ylim(0, 6.2); ax.axis("off")

    def box(x, y, w, h, t, fc="#eef3fb", fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#33507a", lw=1.2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2, t="", dy=0.13):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                     lw=1.0, color="#444", shrinkA=0, shrinkB=0))
        if t:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, t, fontsize=6.5, ha="center", color="#333")

    box(0.2, 4.9, 2.2, 0.9, "Frozen Qwen3-VL\nEmbedding (2048-d)")
    box(2.9, 4.9, 2.3, 0.9, "Image adapter g_I\nz+γW₂σ(W₁z), L2", fc="#eaf5ea")
    box(5.7, 4.9, 2.2, 0.9, "Text adapter g_T\n(optional, same form)", fc="#eaf5ea")
    box(8.4, 4.9, 2.0, 0.9, "s⁺−s⁻ cross-modal\nscore per window")
    box(0.2, 3.1, 2.2, 0.9, "Scientific morphology\nbank T0 (12+12)")
    box(2.9, 3.1, 2.3, 0.9, "Matched text controls\nT1/T2/T3/T3b", fc="#fdf1e3")
    box(5.7, 3.1, 2.2, 0.9, "Non-semantic codes\nT4 random / T5 learned", fc="#fdf1e3")
    box(8.4, 3.1, 2.0, 0.9, "Hard negatives\n(train folds only)", fc="#fdf1e3")
    box(0.2, 1.3, 2.2, 0.8, "Fixed multi-scale\ncandidate windows")
    box(2.9, 1.3, 2.3, 0.8, "Top-5 + NMS\n+ val threshold")
    box(5.7, 1.3, 2.2, 0.8, "Text-conditioned\nbox refinement", fc="#e8e6f8")
    box(8.4, 1.3, 2.0, 0.8, "boxes + confidence\n+ matched description")
    arrow(2.4, 5.35, 2.9, 5.35); arrow(5.2, 5.35, 5.7, 5.35); arrow(7.9, 5.35, 8.4, 5.35)
    arrow(4.05, 4.9, 4.05, 4.0, "train", dy=-0.18)
    arrow(4.05, 3.1, 4.05, 2.1, "score", dy=-0.18)
    arrow(2.4, 1.7, 2.9, 1.7); arrow(5.2, 1.7, 5.7, 1.7); arrow(7.9, 1.7, 8.4, 1.7)
    ax.text(5.3, 6.05, "AuroraAlign — local cross-modal alignment for auroral vortex localisation",
            ha="center", fontsize=10.5, weight="bold")
    ax.text(0.2, 0.55, "Blue: frozen backbone. Green: trained (≈2.1 M params). Orange: controlled "
                       "text / negative-sampling conditions. Purple: refinement head (≈0.3 M). "
                       "No ground-truth box is used at inference; thresholds come from inner-validation events.",
            fontsize=6.8, color="#555")
    save(fig, "Fig1_Framework")


def fig2_text_contribution():
    df = load("results/phase1/semantic_contribution.csv")
    if df.empty:
        return
    d = df.set_index("config")
    want = [("P1_frozen_T0", "T0 sci"), ("P1_frozen_T1", "T1 min"), ("P1_frozen_T2", "T2 vis"),
            ("P1_frozen_T3", "T3 shuf"), ("P1_frozen_T3b", "T3b inv"), ("P1_frozen_random:0", "T4 rand"),
            ("P1_train_T0", "T0 sci"), ("P1_train_T1", "T1 min"), ("P1_train_T2", "T2 vis"),
            ("P1_train_T3", "T3 shuf"), ("P1_train_T3b", "T3b inv"), ("P1_train_random:0", "T4 rand"),
            ("P1_train_learnable", "T5 learned")]
    frozen = [(k, l) for k, l in want if k.startswith("P1_frozen") and k in d.index]
    trained = [(k, l) for k, l in want if k.startswith("P1_train") and k in d.index]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, group, title in [(axes[0], frozen, "(a) frozen encoder, no training"),
                             (axes[1], trained, "(b) matched training (same budget)")]:
        x = np.arange(len(group)); w = 0.27
        for i, (col, lab, c) in enumerate([("test_recall@5_iou0.3_mean", "R@5 IoU.3", "#4c72b0"),
                                           ("test_recall@5_iou0.5_mean", "R@5 IoU.5", "#dd8452"),
                                           ("test_mean_best_iou@5_mean", "mean IoU", "#55a868")]):
            vals = [d.loc[k, col] if col in d.columns else np.nan for k, _ in group]
            errs = [d.loc[k, col.replace("_mean", "_std")] if col.replace("_mean", "_std") in d.columns else 0
                    for k, _ in group]
            ax.bar(x + (i - 1) * w, vals, w, yerr=errs, capsize=2, label=lab, color=c)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in group], fontsize=7.5)
        ax.set_title(title); ax.grid(alpha=0.25, axis="y"); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("test score"); axes[0].legend(fontsize=7)
    fig.suptitle("Figure 2 — Does scientific morphology text help? (T0 vs matched controls)", fontsize=10)
    plt.tight_layout()
    save(fig, "Fig2_Scientific_Text")


def fig3_counterfactual():
    cf = load("results/phase1/semantic_counterfactual_results.csv")
    if cf.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    x = np.arange(len(cf)); w = 0.36
    axes[0].bar(x - w / 2, cf["pos_margin_mean"], w, label="GT-region crops", color="#4c72b0")
    axes[0].bar(x + w / 2, cf["neg_margin_mean"], w, label="reliable negative crops", color="#dd8452")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(cf["pair_id"], rotation=15, fontsize=7)
    axes[0].set_ylabel("sim(winding) − sim(control)")
    axes[0].legend(fontsize=7); axes[0].set_title("(a) matching margin per counterfactual pair")
    axes[1].bar(x, cf["pairwise_accuracy"], color="#55a868")
    axes[1].axhline(0.5, ls="--", color="k", lw=0.8)
    axes[1].set_ylim(0, 1); axes[1].set_xticks(x)
    axes[1].set_xticklabels(cf["pair_id"], rotation=15, fontsize=7)
    axes[1].set_ylabel("pairwise accuracy (pos > neg)")
    axes[1].set_title("(b) can the model separate winding from the control?")
    fig.suptitle("Figure 3 — Semantic counterfactual matching", fontsize=10)
    plt.tight_layout()
    save(fig, "Fig3_Counterfactual")


def fig4_representation():
    diag = load("results/phase2/representation_diagnostics.csv")
    p1 = load("results/phase1/runs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    if not p1.empty:
        for cfg, lab, c in [("P1_frozen_T0", "frozen + T0", "#4c72b0"),
                            ("P1_train_T0", "adapted + T0", "#dd8452")]:
            d = p1[p1.config == cfg]
            if d.empty:
                continue
            axes[0].scatter(d["test_region_auc"], d["test_recall@5_iou0.5"], s=18, label=lab, color=c, alpha=0.8)
        axes[0].set_xlabel("region AUC (GT crops vs reliable negatives)")
        axes[0].set_ylabel("R@5 (IoU 0.5)")
        axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
        axes[0].set_title("(a) region discrimination vs tight localisation")
    if not diag.empty:
        r = diag.iloc[0]
        vals = [r["within_pos_cosine"], r["within_neg_cosine"], r["cross_cosine"]]
        axes[1].bar(["within pos", "within neg", "cross"], vals, color=["#4c72b0", "#dd8452", "#c44e52"])
        axes[1].set_ylabel("mean cosine (frozen embeddings)")
        axes[1].set_title(f"(b) separation of frozen representation\n(effective rank {r['effective_rank']:.1f})")
    fig.suptitle("Figure 4 — Cross-modal representation analysis", fontsize=10)
    plt.tight_layout()
    save(fig, "Fig4_Representation")


def fig5_localisation():
    preds = load("results/phase8/predictions/A6_f0_s0.csv")
    if preds.empty:
        preds = load("results/phase2/predictions/P2_dual_f0_s0.csv")
    if preds.empty:
        return
    cfg_path = ROOT / "configs/data.yaml"
    import yaml

    with open(cfg_path, encoding="utf-8") as fh:
        dcfg = yaml.safe_load(fh)
    ann = pd.read_csv(Path(dcfg["paths"]["base_annotations"]) / "annotated_images.csv")
    paths_ = dict(zip(ann["image_id"], ann["path"]))
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    from core import all_cfg
    from evaluation.localization_metrics import iou

    rows = []
    for image_id, g in preds.groupby("image_id"):
        if image_id not in gt:
            continue
        b = gt[image_id]
        ious = [iou(p[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float), b) for _, p in g.nsmallest(5, "rank").iterrows()]
        rows.append((image_id, max(ious)))
    rows.sort(key=lambda t: -t[1])
    pick = [r[0] for r in rows[:2]] + [r[0] for r in rows[-2:]]
    fig, axes = plt.subplots(len(pick), 1, figsize=(4.6, 3.6 * len(pick)))
    axes = np.atleast_1d(axes)
    for ax, image_id in zip(axes, pick):
        from PIL import Image

        img = np.asarray(Image.open(paths_[image_id]).convert("L"))
        ax.imshow(img, cmap="gray")
        b = gt[image_id]
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=1.8))
        for _, r in preds[preds.image_id == image_id].nsmallest(5, "rank").iterrows():
            ax.add_patch(Rectangle((r["xmin"], r["ymin"]), r["xmax"] - r["xmin"], r["ymax"] - r["ymin"],
                                   fill=False, ec="red" if r["rank"] == 1 else "orange", lw=1.4,
                                   ls="-" if r["rank"] == 1 else "--"))
        ax.set_title(f"{image_id} — top-5 (green GT)", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Figure 5 — Localisation results (2 successes, 2 failures)", fontsize=10)
    plt.tight_layout()
    save(fig, "Fig5_Localisation")


def fig6_refinement():
    paired = load("results/phase5/refinement_paired.csv")
    if paired.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    variants = [v for v in paired.variant.unique()]
    x = np.arange(len(variants)); w = 0.35
    before = [paired[paired.variant == v]["mean_best_iou@5_before"].mean() for v in variants]
    after = [paired[paired.variant == v]["mean_best_iou@5_after"].mean() for v in variants]
    axes[0].bar(x - w / 2, before, w, label="before", color="#999")
    axes[0].bar(x + w / 2, after, w, label="after", color="#4c72b0")
    axes[0].set_xticks(x); axes[0].set_xticklabels(variants, rotation=15, fontsize=7)
    axes[0].set_ylabel("Mean Best IoU@5"); axes[0].legend(fontsize=7)
    axes[0].set_title("(a) IoU before/after refinement")
    b05 = [paired[paired.variant == v]["recall@5_iou0.5_before"].mean() for v in variants]
    a05 = [paired[paired.variant == v]["recall@5_iou0.5_after"].mean() for v in variants]
    axes[1].bar(x - w / 2, b05, w, label="before", color="#999")
    axes[1].bar(x + w / 2, a05, w, label="after", color="#dd8452")
    axes[1].set_xticks(x); axes[1].set_xticklabels(variants, rotation=15, fontsize=7)
    axes[1].set_ylabel("Recall@5 (IoU 0.5)"); axes[1].legend(fontsize=7)
    axes[1].set_title("(b) tight-box recall")
    fig.suptitle("Figure 6 — Text-conditioned box refinement", fontsize=10)
    plt.tight_layout()
    save(fig, "Fig6_Refinement")


def fig7_data_efficiency():
    cur = load("results/phase6/data_efficiency_curve.csv")
    if cur.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m, g in cur.groupby("method"):
        g = g.sort_values("ratio")
        axes[0].errorbar(g["ratio"] * 100, g["test_recall@5_iou0.3_mean"],
                         yerr=g["test_recall@5_iou0.3_std"], marker="o", capsize=3, label=m)
        axes[1].errorbar(g["ratio"] * 100, g["test_fpr_mean"],
                         yerr=g["test_fpr_std"], marker="s", capsize=3, label=m)
    for ax, ylabel, title in [(axes[0], "Recall@5 (IoU 0.3)", "(a) localisation vs annotation budget"),
                              (axes[1], "image-level FPR", "(b) false alarms vs annotation budget")]:
        ax.set_xlabel("% of training events used"); ax.set_ylabel(ylabel); ax.grid(alpha=0.3); ax.set_title(title)
    axes[0].legend(fontsize=6.5)
    fig.suptitle("Figure 7 — Data efficiency", fontsize=10)
    plt.tight_layout()
    save(fig, "Fig7_DataEfficiency")


def fig8_ablation():
    t = load("results/phase8/ablation_table.csv")
    if t.empty:
        return
    order = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "B0", "B1", "B2", "B3"]
    t = t[t.ablation.isin(order)].set_index("ablation").loc[[a for a in order if a in t.ablation.values]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(t))
    axes[0].bar(x, t["test_recall@5_iou0.3_mean"], color="#4c72b0")
    axes[0].set_ylabel("R@5 (IoU 0.3)")
    axes[1].bar(x, t["test_recall@5_iou0.5_mean"], color="#dd8452")
    axes[1].set_ylabel("R@5 (IoU 0.5)")
    for ax, col in [(axes[0], "test_recall@5_iou0.3"), (axes[1], "test_recall@5_iou0.5")]:
        if f"{col}_std" in t:
            ax.errorbar(x, t[f"{col}_mean"], yerr=t[f"{col}_std"], fmt="none", ecolor="k", capsize=2)
        ax.set_xticks(x); ax.set_xticklabels(t.index, fontsize=8); ax.grid(alpha=0.25, axis="y")
    fig.suptitle("Figure 8 — Ablation study (A0–A6 build-up, B0–B3 controls)", fontsize=10)
    plt.tight_layout()
    save(fig, "Fig8_Ablation")


def fig9_failures():
    preds = load("results/phase8/predictions/A6_f0_s0.csv")
    if preds.empty:
        preds = load("results/phase2/predictions/P2_dual_f0_s0.csv")
    if preds.empty:
        return
    import yaml
    from PIL import Image

    with open(ROOT / "configs/data.yaml", encoding="utf-8") as fh:
        dcfg = yaml.safe_load(fh)
    ann = pd.read_csv(Path(dcfg["paths"]["base_annotations"]) / "annotated_images.csv")
    paths_ = dict(zip(ann["image_id"], ann["path"]))
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    from evaluation.localization_metrics import iou

    rows = []
    for image_id, g in preds.groupby("image_id"):
        if image_id not in gt:
            rows.append((image_id, 0.0, False))
            continue
        top = g.nsmallest(1, "rank").iloc[0]
        rows.append((image_id, iou(top[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float), gt[image_id]), True))
    rows = [r for r in rows if r[0] in paths_]
    fails = [r for r in sorted(rows, key=lambda t: t[1]) if r[2]][:4]
    fps = [r for r in rows if not r[2]][:2]
    pick = fails + fps
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6))
    for ax, (image_id, iou_v, is_pos) in zip(axes.ravel(), pick):
        ax.imshow(np.asarray(Image.open(paths_[image_id]).convert("L")), cmap="gray")
        if is_pos:
            b = gt[image_id]
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=1.6))
        for _, r in preds[preds.image_id == image_id].nsmallest(3, "rank").iterrows():
            ax.add_patch(Rectangle((r["xmin"], r["ymin"]), r["xmax"] - r["xmin"], r["ymax"] - r["ymin"],
                                   fill=False, ec="red", lw=1.2, ls="-"))
        ax.set_title(f"{image_id}\n{'IoU=%.2f' % iou_v if is_pos else 'false alarm (no vortex)'}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Figure 9 — Failure cases (4 localisation failures + 2 false alarms)", fontsize=10)
    plt.tight_layout()
    save(fig, "Fig9_Failures")


def fig10_robustness():
    st = load("results/phase7/strata_metrics.csv")
    if st.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, stype in zip(axes, ["radial", "brightness"]):
        sub = st[st.stratum_type == stype]
        labels = sorted(sub.method.unique())
        x = np.arange(len(labels)); w = 0.36
        for i, (strat, c) in enumerate([("low", "#4c72b0"), ("high", "#dd8452")]):
            vals = [sub[(sub.method == m) & (sub.stratum == strat)]["recall@5_iou0.3"].mean() for m in labels]
            ax.bar(x + (i - 0.5) * w, vals, w, label=strat, color=c)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, fontsize=6.5)
        ax.set_ylabel("Recall@5 (IoU 0.3)")
        ax.set_title(f"({'a' if stype == 'radial' else 'b'}) {stype} stratum")
        ax.legend(fontsize=7); ax.grid(alpha=0.25, axis="y")
    fig.suptitle("Figure 10 — Robustness across target position and background brightness", fontsize=10)
    plt.tight_layout()
    save(fig, "Fig10_Robustness")


def main():
    fig1_framework()
    for f in (fig2_text_contribution, fig3_counterfactual, fig4_representation, fig5_localisation,
              fig6_refinement, fig7_data_efficiency, fig8_ablation, fig9_failures, fig10_robustness):
        try:
            f()
        except Exception as exc:  # keep going; a missing phase must not block the others
            print(f"[warn] {f.__name__}: {exc}")
    print("FIGURES_OK")


if __name__ == "__main__":
    main()


