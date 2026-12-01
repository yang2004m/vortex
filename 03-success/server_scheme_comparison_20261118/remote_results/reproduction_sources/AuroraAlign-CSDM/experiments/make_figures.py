"""Figures 1-10 for AuroraAlign-CSDM (all from measured results)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdm_utils.common import P, ensure_dirs, load_config, logger, save_csv  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from subspace.shared_projector import (fusion, orthogonality_check, project,  # noqa: E402
                                       residual, soft_suppress)
from subspace.statistics import (effective_rank, normalize,  # noqa: E402
                                 principal_angles, spectrum,
                                 subspace_overlap, top_components)
from subspace.svd_initializer import build_fold_subspace  # noqa: E402
from training.cv import load_checkpoint, make_scorer  # noqa: E402
from training.trainer import load_chosen_projection  # noqa: E402
from visualization.style import COLORS, save  # noqa: E402

R = ROOT / "results"


def fig1_spectra(data, out):
    V = normalize(data.region_z.astype(np.float64))
    T = normalize(data.text_t.astype(np.float64))
    sv, st = spectrum(V), spectrum(T)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    axes[0].plot(sv["s"] / sv["s"].max(), lw=1.4, color=COLORS["match"], label="image")
    axes[0].plot(st["s"] / st["s"].max(), lw=1.4, color=COLORS["mismatch"], label="text")
    axes[0].set_yscale("log"); axes[0].set_xlabel("component")
    axes[0].set_ylabel("normalized singular value"); axes[0].legend()
    axes[0].set_title("(a) singular-value decay")
    cv = np.cumsum(sv["s"] ** 2) / np.sum(sv["s"] ** 2)
    ct = np.cumsum(st["s"] ** 2) / np.sum(st["s"] ** 2)
    axes[1].plot(cv, lw=1.4, color=COLORS["match"], label="image")
    axes[1].plot(ct, lw=1.4, color=COLORS["mismatch"], label="text")
    axes[1].axhline(0.9, color="k", ls=":", lw=1)
    axes[1].set_xlabel("components"); axes[1].set_ylabel("cumulative energy")
    axes[1].legend(); axes[1].set_title("(b) cumulative energy")
    fig.tight_layout()
    save(fig, out / "F1_spectra.png")


def fig2_common_energy(data, out):
    p = P()
    ch = json.loads((p["out_metadata"] / "chosen_projection.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    allv, allt = [], []
    for fold in range(5):
        c = ch[str(fold)]
        Uc, _ = build_fold_subspace(data.region_z.astype(np.float64),
                                    data.text_t.astype(np.float64), data.fold, fold,
                                    c["method"], int(c["k"]),
                                    {"mixed_pca": load_config("subspace")["statistics"]["mixed_pca"],
                                     "intersection": load_config("subspace")["statistics"]["intersection"]},
                                    save=False)
        idx = np.where(data.fold != fold)[0]
        allv.append(np.sum((normalize(data.region_z[idx]) @ Uc) ** 2, axis=1))
        allt.append(np.sum((normalize(data.text_t) @ Uc) ** 2, axis=1))
    axes[0].hist(np.concatenate(allv), bins=40, alpha=0.7, label="image (train folds)")
    axes[0].hist(np.concatenate(allt), bins=40, alpha=0.7, label="text")
    axes[0].set_xlabel("common-subspace energy  ||Pc z||^2 / ||z||^2")
    axes[0].set_ylabel("count"); axes[0].legend()
    axes[0].set_title("(a) per-vector common energy")
    G = pd.read_csv(R / "phase2/projection_grid.csv")
    d = G[(G.subspace == "common") & (G.fold == 0)]
    for k in sorted(d.k_requested.unique())[:6]:
        s = d[d.k_requested == k].sort_values("alpha")
        axes[1].plot(s["alpha"], s["mean_common_energy"], marker="o", ms=3, label=f"k={k}")
    axes[1].set_xlabel(r"$\alpha$"); axes[1].set_ylabel("remaining common energy")
    axes[1].set_title("(b) energy vs suppression strength (fold 0)")
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    save(fig, out / "F2_common_energy.png")


def fig3_similarity_matrices(data, out):
    p = P()
    ch = json.loads((p["out_metadata"] / "chosen_projection.json").read_text(encoding="utf-8"))
    c = ch["0"]
    Uc, _ = build_fold_subspace(data.region_z.astype(np.float64),
                                data.text_t.astype(np.float64), data.fold, 0,
                                c["method"], int(c["k"]),
                                {"mixed_pca": load_config("subspace")["statistics"]["mixed_pca"],
                                 "intersection": load_config("subspace")["statistics"]["intersection"]},
                                save=False)
    V = normalize(data.region_z); T = normalize(data.text_t)
    reps = {
        "raw": (V, T),
        "common": (normalize(project(V, Uc)), normalize(project(T, Uc))),
        "residual": (normalize(residual(V, Uc)), normalize(residual(T, Uc))),
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, (name, (a, b)) in zip(axes, reps.items()):
        M = a @ b.T
        im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0.0, vmax=0.7)
        ax.set_title(f"{name} regions x texts (mean {M.mean():.3f})")
        ax.set_xlabel("112 texts"); ax.set_ylabel("354 regions")
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.040, pad=0.02)
    fig.tight_layout()
    save(fig, out / "F3_similarity_matrices.png")


def fig4_text_gram(data, out):
    p = P()
    ch = json.loads((p["out_metadata"] / "chosen_projection.json").read_text(encoding="utf-8"))
    c = ch["0"]
    Uc, _ = build_fold_subspace(data.region_z.astype(np.float64),
                                data.text_t.astype(np.float64), data.fold, 0,
                                c["method"], int(c["k"]),
                                {"mixed_pca": load_config("subspace")["statistics"]["mixed_pca"],
                                 "intersection": load_config("subspace")["statistics"]["intersection"]},
                                save=False)
    T = normalize(data.text_t)
    G0 = T @ T.T
    G1 = normalize(residual(T, Uc)) @ normalize(residual(T, Uc)).T
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, G, name in [(axes[0], G0, "raw"), (axes[1], G1, "residual (common removed)")]:
        im = ax.imshow(G, cmap="viridis", vmin=-0.2, vmax=1.0)
        ax.set_title(f"text Gram, {name}")
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.tight_layout()
    save(fig, out / "F4_text_gram.png")


def fig5_pca(data, out):
    p = P()
    ch = json.loads((p["out_metadata"] / "chosen_projection.json").read_text(encoding="utf-8"))
    Uc, _ = build_fold_subspace(data.region_z.astype(np.float64),
                                data.text_t.astype(np.float64), data.fold, 0,
                                ch["0"]["method"], int(ch["0"]["k"]),
                                {"mixed_pca": load_config("subspace")["statistics"]["mixed_pca"],
                                 "intersection": load_config("subspace")["statistics"]["intersection"]},
                                save=False)
    T = normalize(data.text_t)
    pol = data.tman["polarity"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, X, name in [(axes[0], T, "raw"), (axes[1], normalize(residual(T, Uc)), "residual")]:
        Xc = X - X.mean(0, keepdims=True)
        U, s, _ = np.linalg.svd(Xc, full_matrices=False)
        pc = U[:, :2] * s[:2]
        for k in ["positive", "negative", "guidance", "context", "ambiguous"]:
            sel = pol == k
            ax.scatter(pc[sel, 0], pc[sel, 1], s=18, alpha=0.8, label=k)
        ax.set_title(name); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    save(fig, out / "F5_pca_before_after.png")


def fig6_er_curves(out):
    f = R / "phase5/representation_curves.csv"
    if not f.exists():
        return
    H = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for m, g in H.groupby("method"):
        gg = g.dropna(subset=["image_effective_rank"])
        axes[0].plot(gg["epoch"], gg["image_effective_rank"], label=m, color=COLORS.get(m))
        if "common_energy" in gg:
            g2 = gg.dropna(subset=["common_energy"])
            if len(g2):
                axes[1].plot(g2["epoch"], g2["common_energy"], label=m, color=COLORS.get(m))
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("image effective rank")
    axes[0].set_title("(a) image ER"); axes[0].legend(fontsize=6)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("common energy")
    axes[1].set_title("(b) common energy")
    fig.tight_layout()
    save(fig, out / "F6_ER_curves.png")


def fig7_suppression(out):
    f = R / "phase2/projection_grid.csv"
    if not f.exists():
        return
    G = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    d = G[(G.fold == 0) & (G.subspace == "common")]
    for k in sorted(d.k_requested.unique())[:6]:
        s = d[d.k_requested == k].sort_values("alpha")
        axes[0].plot(s["alpha"], s["test_recall@5_iou0.5"], marker="o", ms=3, label=f"k={k}")
    axes[0].axhline(G[G.subspace == "none"]["test_recall@5_iou0.5"].mean(),
                    color="k", ls=":", lw=1, label="M0")
    axes[0].set_xlabel(r"$\alpha$"); axes[0].set_ylabel("R@5 @ IoU>=0.5")
    axes[0].set_title("(a) suppression strength vs localization (fold 0)")
    axes[0].legend(fontsize=6)
    axes[1].scatter(G["mean_common_energy"], G["test_mean_best_iou@5"], s=6, alpha=0.4)
    axes[1].set_xlabel("remaining common energy"); axes[1].set_ylabel("Mean Best IoU@5")
    axes[1].set_title("(b) energy vs IoU (all configs, all folds)")
    fig.tight_layout()
    save(fig, out / "F7_suppression_vs_localization.png")


def fig8_text_conditioned(out):
    p = P()
    f = R / "phase6/summary.json"
    if not f.exists():
        return
    s = json.loads(f.read_text(encoding="utf-8"))
    ov = pd.DataFrame(s["overlap"]).set_index("method")
    wk = pd.DataFrame(s["weak_consistency"]).set_index("method")
    rp = pd.DataFrame(s["rephrase"]).set_index("method")
    methods = [m for m in ov.index]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    axes[0].bar(range(len(methods)), ov.loc[methods, "top5_jaccard_mean"], color="#1f77b4")
    axes[0].set_xticks(range(len(methods))); axes[0].set_xticklabels(methods, fontsize=7)
    axes[0].set_ylabel("top-5 Jaccard between texts")
    axes[0].set_title("(a) text-conditioned overlap")
    axes[1].bar(range(len(methods)), wk.loc[methods, "mean_rank"], color="#ff7f0e")
    axes[1].set_xticks(range(len(methods))); axes[1].set_xticklabels(methods, fontsize=7)
    axes[1].set_ylabel("mean rank of matched probe")
    axes[1].set_title("(b) weak-label consistency")
    fig.tight_layout()
    save(fig, out / "F8_text_conditioned.png")


def fig9_vs_prototype(out):
    f = R / "final_comparison.csv"
    if not f.exists():
        return
    comp = pd.read_csv(f).set_index("method")
    methods = [m for m in ["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D7s", "D8"]
               if m in comp.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, metric, title in [(axes[0], "recall@5_iou0.5", "R@5 @ IoU>=0.5"),
                              (axes[1], "mean_best_iou@5", "Mean Best IoU@5")]:
        ax.bar(range(len(methods)), comp.loc[methods, f"{metric}_mean"],
               yerr=comp.loc[methods, f"{metric}_std"], capsize=3,
               color=[COLORS.get(m, "#888") for m in methods])
        ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods, fontsize=7)
        ax.set_title(title)
    fig.tight_layout()
    save(fig, out / "F9_vs_prototype.png")


def fig10_cases(data, out):
    p = P()
    pi = R / "phase7/per_image_metrics.csv"
    if not pi.exists():
        return
    per = pd.read_csv(pi)
    sub = per[(per.method == "D2") & (per.is_positive == 1)]
    if len(sub) == 0:
        return
    order = sub.groupby("image_id")["best_iou"].mean().sort_values()
    worst, best = order.index[:2].tolist(), order.index[-2:].tolist()
    chosen = list(zip(best, ["success", "success"])) + list(zip(worst, ["failure", "failure"]))
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2))
    man = data.man.set_index("image_id")
    for ax, (iid, tag) in zip(axes.ravel(), chosen):
        ax.imshow(plt.imread(man.loc[iid, "original_image"]), cmap="gray")
        r = man.loc[iid]
        ax.add_patch(Rectangle((r["box_x0"], r["box_y0"]), r["box_w"], r["box_h"],
                               fill=False, ec="white", ls="--", lw=1.2))
        ax.set_title(f"{tag}: {iid}\nIoU {order[iid]:.2f} | {str(r['morphology_labels'])[:44]}",
                     fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("D2 localization: successes (top) and failures (bottom); white dashed = GT",
                 fontsize=9)
    fig.tight_layout()
    save(fig, out / "F10_cases.png")


def main() -> None:
    p = ensure_dirs()
    log = logger("make_figures", p["out_reports"])
    out = p["out_figures"]
    data = load_bundle(with_candidates=True)
    fig1_spectra(data, out)
    fig2_common_energy(data, out)
    fig3_similarity_matrices(data, out)
    fig4_text_gram(data, out)
    fig5_pca(data, out)
    fig6_er_curves(out)
    fig7_suppression(out)
    fig8_text_conditioned(out)
    fig9_vs_prototype(out)
    fig10_cases(data, out)
    log.info("figures written to %s", out)
    print("FIGURES_OK")


if __name__ == "__main__":
    main()
