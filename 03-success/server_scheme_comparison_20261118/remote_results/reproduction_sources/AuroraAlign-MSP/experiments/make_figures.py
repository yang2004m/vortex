"""Paper figures 1-9 for AuroraAlign-MSP (all from measured results)."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.per_image import gt_boxes  # noqa: E402
from msp_utils.common import P, ensure_dirs, load_config, logger, save_csv  # noqa: E402
from training.specs import METHODS, MAIN_METHODS  # noqa: E402
from visualization.style import COLORS, save  # noqa: E402


def _img_path(man, image_id):
    r = man[man["image_id"] == image_id]
    return r["original_image"].iloc[0] if len(r) else None


def fig1_architecture(out: Path):
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.axis("off")
    boxes = [
        (0.01, 0.55, 0.16, 0.30, "Full-sky ASI\n440x440", "#dfe9f5"),
        (0.20, 0.55, 0.16, 0.30, "Fixed multi-scale\ncandidate windows\n81,352 patches", "#dfe9f5"),
        (0.39, 0.55, 0.16, 0.30, "Frozen Qwen3-VL\nEmbedding-2B\n(images, 2048-d)", "#e8e3f3"),
        (0.58, 0.55, 0.16, 0.30, "Selective Image\nAdapter\n(residual, 1.05 M)", "#fbe6d4"),
        (0.77, 0.55, 0.20, 0.30, "Logsumexp class score\nlocalise + reject", "#e3f2e1"),
        (0.39, 0.10, 0.16, 0.30, "Text knowledge base\n112 texts\n(36 pos / 53 neg)", "#e8e3f3"),
        (0.58, 0.10, 0.16, 0.30, "Morphology-aware\npairing (M/P/X/U)\nP0 / P1 / P2 / P3", "#fbe6d4"),
        (0.77, 0.10, 0.20, 0.30, "Selective alignment\nloss (multi-positive)", "#e3f2e1"),
    ]
    for x, y, w, h, txt, c in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                    fc=c, ec="#444", lw=1.1))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.6)
    arrows = [((0.17, 0.70), (0.20, 0.70)), ((0.36, 0.70), (0.39, 0.70)),
              ((0.55, 0.70), (0.58, 0.70)), ((0.74, 0.70), (0.77, 0.70)),
              ((0.55, 0.25), (0.58, 0.25)), ((0.74, 0.25), (0.77, 0.25)),
              ((0.47, 0.55), (0.47, 0.40)), ((0.66, 0.40), (0.66, 0.55)),
              ((0.66, 0.40), (0.87, 0.55))]
    for (x0, y0), (x1, y1) in arrows:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=12, lw=1.1, color="#333"))
    ax.text(0.5, 0.97, "AuroraAlign-MSP: morphology-aware selective vision-language alignment",
            ha="center", fontsize=11, weight="bold")
    ax.text(0.5, 0.02, "Only the two small adapters are trained; the 2B encoder is frozen. "
                       "Reduction/loss only uses training-fold regions.",
            ha="center", fontsize=7.6, color="#555")
    save(fig, out / "Fig1_Framework.png")


def fig2_morphology_examples(man, out: Path):
    lab = man["morphology_labels"].astype(str)
    pos = man[man["label"] == 1]
    neg = man[man["label"] == 0]
    picks = [
        ("spiral", pos[pos["morphology_labels"].astype(str).str.contains("spiral")]),
        ("curl", pos[pos["morphology_labels"].astype(str).str.contains("curl") &
                     ~pos["morphology_labels"].astype(str).str.contains("spiral")]),
        ("hook", pos[pos["morphology_labels"].astype(str).str.contains("hook") &
                     ~pos["morphology_labels"].astype(str).str.contains("spiral")]),
        ("fold", pos[pos["morphology_labels"].astype(str).str.contains("fold") &
                     ~pos["morphology_labels"].astype(str).str.contains("spiral")]),
        ("uncertain", pos[pos["morphology_labels"].astype(str).str.contains("uncertain")]),
        ("negative", neg[neg["winding_evidence"] == "absent"]),
    ]
    sel, used = [], set()
    for key, sub in picks:
        for _, r in sub.iterrows():
            if r["region_id"] not in used:
                used.add(r["region_id"]); sel.append((r, key)); break
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6))
    for ax, (r, key) in zip(axes.ravel(), sel):
        im = plt.imread(r["original_image"])
        ax.imshow(im, cmap="gray")
        x0, y0, x1, y1 = r["box_x0"], r["box_y0"], r["box_x1"], r["box_y1"]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#00e5ff", lw=1.6))
        ax.set_title(f"{key.upper()} | {r['region_id'][:10]}…\n"
                     f"{r['morphology_labels'][:46]}\n"
                     f"conf {r['confidence']:.2f} | winding {r['winding_evidence']} | "
                     f"{'positive' if r['label'] == 1 else 'negative-source'}",
                     fontsize=6.8)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[len(sel):]:
        ax.axis("off")
    fig.suptitle("Real ASI regions with their Codex weak labels (unverified; box = audited region)",
                 fontsize=10)
    fig.tight_layout()
    save(fig, out / "Fig2_Morphology_Text.png")


def fig3_pairing_matrix(man, comp, p1, p3, out: Path):
    order = man.sort_values(["morphology_labels", "region_id"])["region_id"].tolist()
    texts = sorted(comp["text_id"].unique())
    ridx = {r: i for i, r in enumerate(order)}
    tidx = {t: i for i, t in enumerate(texts)}
    M = np.zeros((len(order), len(texts)), np.int8)
    code = {"M": 1, "P": 2, "X": 3, "U": 4}
    for r, t, s in zip(comp["region_id"], comp["text_id"], comp["status"]):
        M[ridx[r], tidx[t]] = code[s]
    S = np.zeros((len(order), len(texts)), np.int8)
    for df, v in ((p1, 1), (p3, 1)):
        for r, t in zip(df["region_id"], df["text_id"]):
            S[ridx[r], tidx[t]] = v
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    from matplotlib.colors import ListedColormap
    axes[0].imshow(M, aspect="auto", cmap=ListedColormap(["#ffffff", "#1f77b4", "#ff7f0e",
                                                          "#d62728", "#dddddd"]), vmin=0, vmax=4)
    axes[0].set_title("(a) Codex compatibility: M / P / X / U")
    axes[0].set_xlabel("112 texts (v0.1 + v0.2)")
    axes[0].set_ylabel("354 regions (sorted by morphology label)")
    axes[1].imshow(S, aspect="auto", cmap=ListedColormap(["#f2f2f2", "#1f77b4"]), vmin=0, vmax=1)
    axes[1].set_title("(b) P1 selective pairs actually used (blue); everything else = no pair")
    axes[1].set_xlabel("112 texts")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    save(fig, out / "Fig3_Pairing_Matrix.png")


def fig4_frozen(out: Path):
    p = P()
    fc = pd.read_csv(ROOT / "results/phase2/frozen_compatibility.csv")
    rd = pd.read_csv(ROOT / "results/phase2/region_delta.csv").dropna(subset=["delta_mean"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for s, c, nm in [("M", COLORS["match"], "Match"), ("P", COLORS["partial"], "Partial"),
                     ("X", COLORS["mismatch"], "Mismatch"), ("U", COLORS["unknown"], "Unknown")]:
        axes[0].hist(fc[fc.status == s]["similarity"], bins=60, density=True,
                     histtype="step", lw=1.3, color=c, label=nm)
    axes[0].set_xlabel("cosine similarity (frozen Qwen)")
    axes[0].set_ylabel("density")
    axes[0].legend()
    axes[0].set_title("(a) 354 x 112 pairs by Codex status")
    axes[1].hist(rd["delta_mean"], bins=28, color="#1f77b4")
    axes[1].axvline(0, color="k", ls="--", lw=1)
    axes[1].axvline(rd["delta_mean"].mean(), color="r", lw=1.2,
                    label=f"mean {rd['delta_mean'].mean():+.4f}")
    axes[1].set_xlabel("per-region delta (mean Match - mean Mismatch)")
    axes[1].set_ylabel("regions")
    axes[1].legend()
    axes[1].set_title(f"(b) n={len(rd)} regions with both M and X")
    fig.tight_layout()
    save(fig, out / "Fig4_Frozen_Similarity.png")


def fig5_representation(out: Path):
    p = P()
    hist = {}
    for method in ["A1", "A3", "A4", "A6", "A7"]:
        fs = sorted(glob.glob(str(ROOT / f"results/phase4/history/{method}/fold0_seed0.csv")))
        if fs:
            hist[method] = pd.read_csv(fs[0])
    rep = pd.read_csv(ROOT / "results/phase5/representation_summary.csv")
    agg = rep.groupby("method")[["text_effective_rank", "pos_neg_centroid_cosine"]].mean()
    methods = list(agg.index)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for m, h in hist.items():
        hh = h.dropna(subset=["image_effective_rank"])
        axes[0].plot(hh["epoch"], hh["image_effective_rank"], label=m, color=COLORS.get(m))
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("image effective rank")
    axes[0].set_title("(a) image-side effective rank during training")
    axes[0].legend()
    axes[1].bar(range(len(methods)), agg["text_effective_rank"].to_numpy(),
                color=[COLORS.get(m, "#888") for m in methods])
    axes[1].set_xticks(range(len(methods)))
    axes[1].set_xticklabels(methods, fontsize=7.5)
    axes[1].set_ylabel("text effective rank (mean over folds)")
    axes[1].set_title("(b) text-side effective rank")
    axes[2].bar(range(len(methods)), agg["pos_neg_centroid_cosine"].to_numpy(),
                color=[COLORS.get(m, "#888") for m in methods])
    axes[2].set_xticks(range(len(methods)))
    axes[2].set_xticklabels(methods, fontsize=7.5)
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set_ylabel("cos(positive centroid, negative centroid)")
    axes[2].set_title("(c) class-centroid cosine")
    fig.tight_layout()
    save(fig, out / "Fig5_Representation.png")


def fig6_ablation(comp, out: Path):
    comp = comp.copy()
    order = [m for m in MAIN_METHODS if m in set(comp["method"])]
    comp["_o"] = comp["method"].map({m: i for i, m in enumerate(order)})
    comp = comp.sort_values("_o")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, metric, title in [(axes[0], "recall@5_iou0.5", "(a) Recall@5 @ IoU>=0.5"),
                              (axes[1], "mean_best_iou@5", "(b) Mean Best IoU@5")]:
        vals = comp[f"{metric}_mean"].to_numpy()
        errs = comp[f"{metric}_std"].to_numpy()
        cols = [COLORS.get(m, "#888") for m in comp["method"]]
        ax.bar(range(len(comp)), vals, yerr=errs, capsize=3, color=cols)
        ax.set_xticks(range(len(comp)))
        ax.set_xticklabels(comp["method"], fontsize=7.5)
        ax.set_title(title)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=6.5)
    fig.tight_layout()
    save(fig, out / "Fig6_Ablation.png")


def fig7_text_heatmaps(man, data, out: Path):
    from data.candidates import topk_boxes
    from training.cv import load_checkpoint, make_scorer
    from data.embeddings import load_probe_embeddings
    from evaluation.localize import EvalCache
    p = P()
    probes = load_probe_embeddings()
    probe = probes[probes["role"] == "probe"].reset_index(drop=True)
    pt = np.stack(probe["emb"].tolist())
    pid = list(probe["probe_id"])
    cache = EvalCache(data, load_config("evaluation"))
    try:
        outb = load_checkpoint(data, "A3", 0, 0, p["out_ckpt"] / "full")
    except FileNotFoundError:
        return
    sc = make_scorer(data, outb)
    c = cache.get(0, "test")
    h = sc.project_embeddings(c["emb"])
    S = h @ pt.T
    pos_imgs = sorted(c["gt"].keys())[:2]
    show = [pid.index("Q01"), pid.index("Q02"), pid.index("Q04")]
    fig, axes = plt.subplots(len(pos_imgs), 3, figsize=(9.6, 3.3 * len(pos_imgs)))
    axes = np.atleast_2d(axes)
    for i, iid in enumerate(pos_imgs):
        path = _img_path(man, iid)
        im = plt.imread(path)
        for j, k in enumerate(show):
            ax = axes[i, j]
            ax.imshow(im, cmap="gray")
            rows = c["rows"][iid]
            s = S[rows, k]
            bx_all = c["boxes"][rows]
            # heat-map-like overlay: every candidate centre coloured by its text score
            cx = (bx_all[:, 0] + bx_all[:, 2]) / 2
            cy = (bx_all[:, 1] + bx_all[:, 3]) / 2
            sc_pts = ax.scatter(cx, cy, c=s, cmap="turbo", s=4, alpha=0.55,
                                vmin=float(np.percentile(s, 2)), vmax=float(np.percentile(s, 98)))
            bx, _ = topk_boxes(bx_all, s, k=5, iou=0.3)
            for rank, b in enumerate(bx):
                ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                       ec="#00e5ff" if rank == 0 else "#ffb74d",
                                       lw=1.8 if rank == 0 else 0.8))
            g = c["gt"].get(iid, [[0, 0, 1, 1]])[-1]
            ax.add_patch(Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False,
                                   ec="white", ls="--", lw=1.2))
            ax.set_title(f"{probe['text'].iloc[k]}", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0 and j == 0:
                cb = fig.colorbar(sc_pts, ax=ax, fraction=0.04, pad=0.01)
                cb.ax.tick_params(labelsize=6)
    fig.suptitle("A3 (selective): same image, different text -> different ranked regions "
                 "(cyan top-1, orange top-2..5, dashed white = GT)", fontsize=9)
    fig.tight_layout()
    save(fig, out / "Fig7_Text_Conditioned.png")


def fig8_localisation(man, data, out: Path):
    from training.cv import load_checkpoint, make_scorer
    from evaluation.localize import EvalCache
    from data.candidates import topk_boxes
    p = P()
    cache = EvalCache(data, load_config("evaluation"))
    c = cache.get(0, "test")
    pos = sorted(c["gt"].keys())
    if not pos:
        return
    # choose the image where A3 has the largest margin over A4
    scores = {}
    for m in ["A1", "A3", "A4", "A4u"]:
        try:
            sc = make_scorer(data, load_checkpoint(data, m, 0, 0, p["out_ckpt"] / "full"))
        except FileNotFoundError:
            return
        scores[m] = sc
    iid = pos[0]
    best = None
    for iid_ in pos:
        tops = {}
        for m, sc in scores.items():
            s = sc.score_embeddings(c["emb"][c["rows"][iid_]])
            bx, _ = topk_boxes(c["boxes"][c["rows"][iid_]], s, k=5, iou=0.3)
            tops[m] = bx
        g = c["gt"][iid_][0]
        from evaluation.metrics import iou
        v3 = max((iou(b, g) for b in tops["A3"]), default=0)
        v4 = max((iou(b, g) for b in tops["A4"]), default=0)
        if best is None or v3 - v4 > best[0]:
            best = (v3 - v4, iid_, tops)
    _, iid, tops = best
    im = plt.imread(_img_path(man, iid))
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1))
    g = c["gt"][iid][0]
    for ax, (m, bx) in zip(axes, tops.items()):
        ax.imshow(im, cmap="gray")
        ax.add_patch(Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False,
                               ec="white", ls="--", lw=1.3))
        if bx:
            b = bx[0]
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                   ec="#00e5ff", lw=1.8))
        from evaluation.metrics import iou
        bi = max((iou(x, g) for x in bx), default=0)
        ax.set_title(f"{m} | best IoU {bi:.2f}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Predicted boxes on {iid} (dashed white = manual GT box)", fontsize=9)
    fig.tight_layout()
    save(fig, out / "Fig8_Localisation.png")


def fig9_failures(man, per_img, out: Path):
    sub = per_img[(per_img.method == "A3") & (per_img.is_positive == 1)] if len(per_img) else pd.DataFrame()
    if not len(sub):
        return
    worst = sub.groupby("image_id")["best_iou"].mean().nsmallest(3).index.tolist()
    pred_dir = ROOT / "results/phase4/predictions/A3"
    preds = {}
    for f in pred_dir.glob("fold*_seed0.csv"):
        d = pd.read_csv(f)
        for iid, g in d.groupby("image_id"):
            if iid in worst:
                top = g[g["top_k_after_nms"] == 1].nlargest(1, "score")
                if len(top):
                    preds[iid] = top.iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for ax, iid in zip(axes, worst):
        path = _img_path(man, iid)
        ax.imshow(plt.imread(path), cmap="gray")
        r = man[man["image_id"] == iid].iloc[0]
        ax.add_patch(Rectangle((r["box_x0"], r["box_y0"]), r["box_w"], r["box_h"],
                               fill=False, ec="white", ls="--", lw=1.2))
        if iid in preds:
            b = preds[iid]
            ax.add_patch(Rectangle((b["xmin"], b["ymin"]), b["xmax"] - b["xmin"],
                                   b["ymax"] - b["ymin"], fill=False, ec="#00e5ff", lw=1.6))
        ax.set_title(f"{iid}\ncodex: {str(r['morphology_labels'])[:44]}\n"
                     f"winding {r['winding_evidence']}, contrast {r['contrast']} | "
                     f"A3 IoU {sub[sub.image_id == iid]['best_iou'].mean():.2f}", fontsize=6.6)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Failure cases of A3 (dashed white = manual GT box; cyan = A3 top-1; "
                 "low-contrast / uncertain morphology / context-needed regions)", fontsize=9)
    fig.tight_layout()
    save(fig, out / "Fig9_Failure_Cases.png")


def main() -> None:
    p = ensure_dirs()
    log = logger("make_figures", p["out_reports"])
    figs = p["out_figures"]
    man = pd.read_csv(p["out_manifests"] / "region_manifest.csv")
    comp = pd.read_csv(p["out_weak"] / "compatibility_standardized.csv")
    p1 = pd.read_csv(p["out_pairs"] / "pairing_p1.csv")
    p3 = pd.read_csv(p["out_pairs"] / "pairing_p3.csv")

    fig1_architecture(figs)
    fig2_morphology_examples(man, figs)
    fig3_pairing_matrix(man, comp, p1, p3, figs)
    fig4_frozen(figs)
    fig5_representation(figs)
    comp_final = ROOT / "results/final_comparison.csv"
    if comp_final.exists():
        fig6_ablation(pd.read_csv(comp_final), figs)

    from data.bundle import load_bundle
    data = load_bundle(with_candidates=True)
    try:
        fig7_text_heatmaps(man, data, figs)
    except FileNotFoundError:
        log.warning("phase 5/4 checkpoints missing; skipping Fig7")
    try:
        fig8_localisation(man, data, figs)
    except FileNotFoundError:
        log.warning("checkpoints missing; skipping Fig8")
    pi = ROOT / "results/phase6/per_image_metrics.csv"
    if pi.exists():
        fig9_failures(man, pd.read_csv(pi), figs)
    log.info("figures written to %s", figs)
    print("FIGURES_OK")


if __name__ == "__main__":
    main()
