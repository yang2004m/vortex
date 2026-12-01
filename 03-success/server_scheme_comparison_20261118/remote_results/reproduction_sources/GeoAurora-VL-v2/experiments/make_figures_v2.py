"""V2 figures (paper-ready, all values from real experiment files).

Fig1  framework / architecture
Fig2  training curves (loss + validation)
Fig3  main comparison (methods x metrics, with baselines)
Fig4  localisation examples (original, GT, top-5 of base vs adapted)
Fig5  rejection: score distributions of vortex vs vortex-free images
Fig6  failure cases
Fig7  event-level CV stability

Usage: python experiments/make_figures_v2.py
"""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.localize import adapter_scorer, base_proto_scorer, load_candidates, rank_image  # noqa: E402
from train.pipeline import load_model  # noqa: E402
from v2common import load_config, load_text_bank  # noqa: E402

FIG = ROOT / "figures" / "Paper_Figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 300})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 10.4); ax.set_ylim(0, 6.0); ax.axis("off")

    def box(x, y, w, h, t, fc="#eef3fb", fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#33507a", lw=1.2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2, t="", dy=0.12):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                     lw=1.0, color="#444444", shrinkA=0, shrinkB=0))
        if t:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, t, fontsize=6.5, ha="center", color="#333")

    box(0.2, 4.6, 2.3, 1.0, "Frozen Qwen3-VL-Embedding\nz, t  (2048-d)")
    box(3.0, 4.6, 2.4, 1.0, "Residual projector\nz' = z + W₂GELU(W₁z)\nL2-normalised", fc="#eaf5ea")
    box(5.9, 4.6, 2.2, 1.0, "Text projector\nt' (dual side)", fc="#eaf5ea")
    box(8.4, 4.6, 1.8, 1.0, "cross-modal score\ncos(z',t'V)−cos(z',t'N)")
    box(0.2, 2.8, 2.3, 1.0, "Reliable regions\n150 boxes ×4 contexts\n+204 negative crops")
    box(3.0, 2.8, 2.4, 1.0, "Hard negatives\ntop-50% base semantic\n(still reliable labels)")
    box(5.9, 2.8, 2.2, 1.0, "Augmented views\nflip/rot/γ consistency")
    box(8.4, 2.8, 1.8, 1.0, "Geometry regulariser\nwinding (q_g-weighted)")
    box(0.2, 1.1, 2.3, 0.9, "fixed multi-scale windows\n(64/110/176), FOV-masked")
    box(3.0, 1.1, 2.4, 0.9, "adapter scoring + NMS\n+ val threshold")
    box(5.9, 1.1, 2.2, 0.9, "local box search\nshift ±6, scale 0.9–1.1")
    box(8.4, 1.1, 1.8, 0.9, "boxes + rejection\n+ matched text")

    arrow(2.5, 5.1, 3.0, 5.1); arrow(5.4, 5.1, 5.9, 5.1); arrow(8.1, 5.1, 8.4, 5.1)
    arrow(4.2, 2.8, 4.2, 2.2, "scores", dy=-0.2)
    arrow(2.5, 1.55, 3.0, 1.55); arrow(5.4, 1.55, 5.9, 1.55); arrow(8.1, 1.55, 8.4, 1.55)
    arrow(1.35, 4.6, 1.35, 3.8, "training only", dy=-0.15)
    ax.text(5.2, 5.85, "GeoAurora-VL v2 — geometry-regularised local cross-modal alignment",
            ha="center", fontsize=10.5, weight="bold")
    ax.text(0.2, 0.5, "Blue: frozen. Green: trained (≈2.1 M params). Orange: regularisation terms. "
                      "No ground-truth box is used at inference; thresholds are chosen on validation events only.",
            fontsize=7, color="#555")
    save(fig, "V2_Fig1_Framework")


def fig2():
    cur = pd.read_csv(ROOT / "results/phase3_training/val_curves.csv")
    rep = pd.read_csv(ROOT / "results/phase3_training/training_report.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for cfg, g in cur.groupby("config"):
        m = g.groupby("epoch")["loss"].mean()
        axes[0].plot(m.index, m.values, lw=1.3, label=cfg)
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("training loss (mean over seeds)")
    axes[0].set_title("(a) optimisation"); axes[0].legend(fontsize=6); axes[0].grid(alpha=0.3)
    order = ["E1_image_side", "E2_dual_side", "E3_dual_hard", "E4_dual_hard_cons", "E5_dual_hard_cons_geo"]
    data = [rep[rep.config == c]["val_recall@5_iou0.3"].to_numpy() for c in order if c in set(rep.config)]
    labs = [c.split("_", 1)[0] for c in order if c in set(rep.config)]
    bp = axes[1].boxplot(data, patch_artist=True, widths=0.6)
    for b in bp["boxes"]:
        b.set_facecolor("#8ecae6")
    axes[1].set_xticklabels(labs, fontsize=7)
    axes[1].set_ylabel("validation Recall@5 (IoU 0.3)")
    axes[1].set_title("(b) validation metric across seeds"); axes[1].grid(alpha=0.3)
    fig.suptitle("Figure 2 — Adapter training", fontsize=10)
    plt.tight_layout()
    save(fig, "V2_Fig2_Training")


def fig3():
    s = pd.read_csv(ROOT / "results/phase8_compare/summary.csv").set_index("method")
    b = pd.read_csv(ROOT / "results/phase8_compare/comparison_boxsearch.csv")
    labels = {"B_position": "pos\nprior", "B_brightness": "bright\nness", "B_visual_thumb": "visual\nclf",
              "E0_base": "E0\nfrozen", "E1_image_side": "E1\nimg", "E2_dual_side": "E2\ndual",
              "E3_dual_hard": "E3\n+hard", "E4_dual_hard_cons": "E4\n+cons",
              "E5_dual_hard_cons_geo": "E5\n+geo", "E7_selected": "E7\nselected"}
    order = [o for o in labels if o in s.index]
    metrics = [("recall@5_iou0.3", "R@5 IoU.3", "#4c72b0"), ("recall@5_iou0.5", "R@5 IoU.5", "#dd8452"),
               ("pointing@1", "Pointing@1", "#55a868")]
    # E6 = best adapter + local box search (mean over the runs in the csv)
    e6 = b[b.config == "E3_dual_hard"] if "config" in b else b
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))
    x = np.arange(len(order) + 1); w = 0.26
    for i, (c, lab, col) in enumerate(metrics):
        vals = [s.loc[o, f"{c}_mean"] for o in order]
        errs = [s.loc[o, f"{c}_std"] if f"{c}_std" in s else 0 for o in order]
        vals.append(float(e6[f"{c}"].mean()) if c != "pointing@1" else float(e6["pointing@1"].mean()))
        errs.append(float(e6[c].std()) if c != "pointing@1" else float(e6["pointing@1"].std()))
        axes[0].bar(x + (i - 1) * w, vals, w, yerr=errs, capsize=2, label=lab, color=col)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([labels[o] for o in order] + ["E6\nE3+box"], fontsize=6.5)
    axes[0].set_ylabel("score"); axes[0].set_ylim(0, 1.05); axes[0].legend(fontsize=7)
    axes[0].set_title("(a) localisation")
    fpr = [s.loc[o, "image_fpr_mean"] for o in order] + [float(e6["image_fpr"].mean())]
    axes[1].bar(x, fpr, color="#c44e52")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([labels[o] for o in order] + ["E6\nE3+box"], fontsize=6.5)
    axes[1].set_ylabel("image-level FPR"); axes[1].set_ylim(0, 1.05)
    axes[1].set_title("(b) rejection on vortex-free images")
    fig.suptitle("Figure 3 — Main comparison (test split, 3 seeds; E6 = best adapter + local box search)", fontsize=10)
    plt.tight_layout()
    save(fig, "V2_Fig3_Comparison")


def _load_gray(path):
    from common import load_gray  # v1

    return load_gray(path)


def predictions_table(cfg, cname="E3_dual_hard", seed=1):
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    neg = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")
    paths = dict(zip(ann["image_id"], ann["path"]))
    paths.update(dict(zip(neg["image_id"], neg["path"])))
    gt = {r["image_id"]: [json.loads(r["box_xyxy"])] for _, r in ann.iterrows()}
    split = pd.read_csv(cfg["paths"]["v1_splits"])
    smap = dict(zip(split["image_id"], split["split"]))
    t_pos, t_neg = load_text_bank(cfg, cfg["text"]["pos_bank"])
    table = load_candidates(cfg, smap)
    model, _ = load_model(ROOT / "results/phase3_training" / f"{cname}_seed{seed}.pt")
    fn = adapter_scorer(model, t_pos, t_neg)
    fn0 = base_proto_scorer(t_pos, t_neg)
    rows = []
    for fn_name, fn_i in (("base", fn0), ("adapted", fn)):
        sc = fn_i(table.emb)
        for image_id in table.idx[table.idx["split"] == "test"]["image_id"].unique():
            boxes, scores = rank_image(table, image_id, sc, topk=5, nms_iou=cfg["localization"]["nms_iou"])
            for r, (b, s) in enumerate(zip(boxes, scores), start=1):
                rows.append({"method": fn_name, "image_id": image_id, "rank": r,
                             "xmin": b[0], "ymin": b[1], "xmax": b[2], "ymax": b[3], "score": s})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/phase8_compare/test_predictions.csv", index=False, encoding="utf-8-sig")
    return df, paths, gt, ann


def fig4():
    cfg = load_config()
    df, paths, gt, ann = predictions_table(cfg)
    # choose two successes (IoU>=0.5) and two failures for the adapted method
    def best_iou(g):
        if not len(g):
            return 0.0
        g0 = gt.get(g.iloc[0]["image_id"])
        if not g0:
            return 0.0
        b = g0[0]
        out = 0.0
        for _, r in g.iterrows():
            x0, y0 = max(b[0], r["xmin"]), max(b[1], r["ymin"])
            x1, y1 = min(b[2], r["xmax"]), min(b[3], r["ymax"])
            inter = max(0, x1 - x0) * max(0, y1 - y0)
            ua = (b[2] - b[0]) * (b[3] - b[1]) + (r["xmax"] - r["xmin"]) * (r["ymax"] - r["ymin"]) - inter
            out = max(out, inter / ua if ua > 0 else 0)
        return out

    ad = df[df.method == "adapted"]
    ious = {i: best_iou(ad[ad.image_id == i]) for i in ad.image_id.unique() if i in gt}
    good = [i for i, v in sorted(ious.items(), key=lambda kv: -kv[1])[:2]]
    bad = [i for i, v in sorted(ious.items(), key=lambda kv: kv[1])[:2]]
    picks = good + bad
    fig, axes = plt.subplots(len(picks), 3, figsize=(10, 3.1 * len(picks)))
    axes = np.atleast_2d(axes)
    for i, image_id in enumerate(picks):
        g = _load_gray(paths[image_id])
        b = gt[image_id][0]
        for j, (meth, title) in enumerate([("base", "frozen Qwen top-5"), ("adapted", "adapted top-5")]):
            ax = axes[i, j]
            ax.imshow(g, cmap="gray")
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=1.8))
            sub = df[(df.method == meth) & (df.image_id == image_id)].sort_values("rank")
            for _, r in sub.iterrows():
                ax.add_patch(Rectangle((r["xmin"], r["ymin"]), r["xmax"] - r["xmin"], r["ymax"] - r["ymin"],
                                       fill=False, ec="red" if r["rank"] == 1 else "orange",
                                       lw=1.4, ls="-" if r["rank"] == 1 else "--"))
            ax.set_title(f"{image_id}\n{title}  (best IoU={ious.get(image_id, 0):.2f})", fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
        ax = axes[i, 2]
        sb = df[(df.method == "base") & (df.image_id == image_id)]
        sa = df[(df.method == "adapted") & (df.image_id == image_id)]
        ax.plot(sb["rank"], sb["score"], "o-", label="frozen Qwen", color="#4c72b0", ms=4)
        ax.plot(sa["rank"], sa["score"], "s-", label="adapted", color="#dd8452", ms=4)
        ax.set_xlabel("rank"); ax.set_ylabel("score"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
        ax.set_title("candidate scores", fontsize=7)
    fig.suptitle("Figure 4 — Localisation examples (green = GT, red = top-1, orange = top-2..5)", fontsize=9.5)
    plt.tight_layout()
    save(fig, "V2_Fig4_Localisation")


def fig5():
    cfg = load_config()
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    gt = set(ann["image_id"])
    split = pd.read_csv(cfg["paths"]["v1_splits"])
    smap = dict(zip(split["image_id"], split["split"]))
    t_pos, t_neg = load_text_bank(cfg, cfg["text"]["pos_bank"])
    table = load_candidates(cfg, smap)
    model, _ = load_model(ROOT / "results/phase3_training/E3_dual_hard_seed1.pt")
    fns = {"frozen Qwen": base_proto_scorer(t_pos, t_neg),
           "adapted (E3)": adapter_scorer(model, t_pos, t_neg)}
    fig, ax = plt.subplots(figsize=(7.4, 4))
    for name, fn in fns.items():
        sc = fn(table.emb)
        pos, neg = [], []
        for image_id in table.idx[table.idx["split"] == "test"]["image_id"].unique():
            boxes, scores = rank_image(table, image_id, sc, topk=1)
            if not scores:
                continue
            (pos if image_id in gt else neg).append(scores[0])
        pos = np.sort(pos); neg = np.sort(neg)
        ax.plot(pos, np.linspace(0, 1, len(pos)), "-", label=f"{name}: vortex images", lw=1.6)
        ax.plot(neg, np.linspace(0, 1, len(neg)), "--", label=f"{name}: vortex-free images", lw=1.6)
    ax.set_xlabel("top-1 score per image"); ax.set_ylabel("empirical CDF")
    ax.set_title("Figure 5 — Rejection: score separation between vortex and vortex-free images")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    save(fig, "V2_Fig5_Rejection")


def fig6():
    cfg = load_config()
    df, paths, gt, ann = predictions_table(cfg)
    ad = df[df.method == "adapted"]
    rows = []
    for image_id in ad.image_id.unique():
        if image_id not in gt:
            continue
        b = gt[image_id][0]
        sub = ad[ad.image_id == image_id]
        r = sub.sort_values("rank").iloc[0]
        x0, y0 = max(b[0], r["xmin"]), max(b[1], r["ymin"])
        x1, y1 = min(b[2], r["xmax"]), min(b[3], r["ymax"])
        inter = max(0, x1 - x0) * max(0, y1 - y0)
        ua = (b[2] - b[0]) * (b[3] - b[1]) + (r["xmax"] - r["xmin"]) * (r["ymax"] - r["ymin"]) - inter
        rows.append({"image_id": image_id, "iou": inter / ua if ua > 0 else 0.0, "score": r["score"]})
    fail = pd.DataFrame(rows).sort_values("iou").head(6)
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for ax, (_, r) in zip(axes.ravel(), fail.iterrows()):
        g = _load_gray(paths[r["image_id"]])
        b = gt[r["image_id"]][0]
        ax.imshow(g, cmap="gray")
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=1.8))
        p = ad[(ad.image_id == r["image_id"]) & (ad["rank"] == 1)].iloc[0]
        ax.add_patch(Rectangle((p["xmin"], p["ymin"]), p["xmax"] - p["xmin"], p["ymax"] - p["ymin"],
                               fill=False, ec="red", lw=1.5))
        ax.set_title(f"{r['image_id']}\ntop-1 IoU={r['iou']:.2f}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Figure 6 — Failure cases of the adapted model (green GT, red top-1)", fontsize=10)
    plt.tight_layout()
    save(fig, "V2_Fig6_Failures")


def fig7():
    p = ROOT / "results/phase9_reliability/cv_runs.csv"
    if not p.exists():
        print("no cv_runs yet")
        return
    cv = pd.read_csv(p)
    order = ["E0_base", "E1_image_side", "E2_dual_side", "E3_dual_hard", "E4_dual_hard_cons", "E5_dual_hard_cons_geo"]
    order = [o for o in order if o in set(cv.config)]
    per_fold = cv.groupby(["config", "fold"])[["recall@5_iou0.3", "recall@5_iou0.5", "image_fpr"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for c in order:
        g = per_fold[per_fold.config == c].sort_values("fold")
        axes[0].plot(g["fold"] + 1, g["recall@5_iou0.5"], "o-", label=c, ms=4)
        axes[1].plot(g["fold"] + 1, g["image_fpr"], "s-", label=c, ms=4)
    axes[0].set_xlabel("event-level fold"); axes[0].set_ylabel("R@5 (IoU 0.5)")
    axes[0].set_title("(a) localisation stability across folds"); axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("event-level fold"); axes[1].set_ylabel("image-level FPR")
    axes[1].set_title("(b) rejection stability across folds"); axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=6)
    fig.suptitle("Figure 7 — Event-level 5-fold cross-validation", fontsize=10)
    plt.tight_layout()
    save(fig, "V2_Fig7_Reliability")


def main():
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7()
    print("FIGURES_OK")


if __name__ == "__main__":
    main()
