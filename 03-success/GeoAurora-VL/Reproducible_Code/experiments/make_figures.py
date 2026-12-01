"""Paper figures 1–10 for GeoAurora-VL (all values come from real experiment files).

Usage: python experiments/make_figures.py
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

from common import load_config, load_gray, save_json  # noqa: E402
from geometry.geometry_extractor import extract_crop_geometry  # noqa: E402
from visualization.geometry_overlay import save_geometry_panel  # noqa: E402

FIG = ROOT / "figures" / "Paper_Figures"
RES = ROOT / "results"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 300,
                     "axes.titlesize": 10, "axes.labelsize": 9})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_xlim(0, 10.4); ax.set_ylim(0, 6.4); ax.axis("off")

    def box(x, y, w, h, t, fc="#eef3fb", fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#33507a", lw=1.2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2, t="", dy=0.14):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                     lw=1.0, color="#444444", shrinkA=0, shrinkB=0))
        if t:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, t, fontsize=6.6, ha="center", color="#333333")

    box(0.2, 5.0, 2.4, 0.9, "ASI image 440×440\n(FOV mask)")
    # geometry branch
    box(3.2, 5.0, 2.2, 0.9, "Preprocess P0–P3\n(contrast / bg / denoise)")
    box(5.9, 5.0, 2.0, 0.9, "Skeleton\nFrangi + top-hat")
    box(8.3, 5.0, 1.9, 0.9, "Curvature · turning\nwinding · topology")
    # semantic branch
    box(3.2, 3.3, 2.2, 0.9, "Qwen3-VL-Embedding\n(frozen, 2048-d)", fc="#fdf0e6")
    box(5.9, 3.3, 2.0, 0.9, "cos(E(P), c_V)\n− cos(E(P), c_N)", fc="#fdf0e6")
    # fusion
    box(3.2, 1.7, 2.2, 0.9, "Geometry scorer\n(LogReg on AGSE)")
    box(5.9, 1.7, 2.0, 0.9, "Calibrate (within-image z)\n+ fusion α / λ·q_g", fc="#eaf5ea")
    box(8.3, 1.7, 1.9, 0.9, "NMS + Top-5\nboxes", fc="#eaf5ea")
    box(5.9, 0.4, 2.0, 0.8, "Geometry box refinement\n(GABR)", fc="#eaf5ea")
    box(8.3, 0.4, 1.9, 0.8, "Recall@K · Pointing\nIoU · proposal oracle", fc="#eaf5ea")

    arrow(2.6, 5.45, 3.2, 5.45)
    arrow(5.4, 5.45, 5.9, 5.45)
    arrow(7.9, 5.45, 8.3, 5.45, "features")
    arrow(2.6, 5.15, 3.2, 3.75, "crops")
    arrow(5.4, 3.75, 5.9, 3.75)
    arrow(8.2, 3.3, 8.5, 2.6, "S_sem")
    arrow(4.3, 5.0, 4.3, 2.6, "S_geo")
    arrow(5.4, 2.15, 5.9, 2.15)
    arrow(7.9, 2.15, 8.3, 2.15)
    arrow(9.25, 1.7, 7.9, 1.2, "top boxes")
    ax.text(5.2, 6.2, "GeoAurora-VL — geometry-constrained vision-language localisation of auroral vortices",
            ha="center", fontsize=10.5, weight="bold")
    ax.text(0.2, 0.1, "Geometry branch (blue): interpretable AGSE descriptors. Semantic branch (orange): frozen Qwen3-VL-Embedding. "
                      "Fusion (green): calibrated linear / reliability-aware re-ranking + geometry box refinement.",
            fontsize=6.8, color="#555555")
    save(fig, "Figure1_Framework")


def fig2():
    """Auroral geometry analysis: image, arc mask, skeleton, curvature, winding."""
    cfg = load_config("baseline.yaml"); cfg["geometry"] = load_config("geometry.yaml")
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    picks = []
    for iid in ["original100_target_T0001", "original100_target_T0005", "new50_positive_N0003"]:
        row = ann[ann.image_id == iid]
        if not row.empty:
            picks.append(row.iloc[0])
    fig, axes = plt.subplots(len(picks), 5, figsize=(15, 3.0 * len(picks)))
    axes = np.atleast_2d(axes)
    for r_i, r in enumerate(picks):
        g = load_gray(r["path"])
        x0, y0, x1, y1 = json.loads(r["box_xyxy"])
        crop = g[int(y0):int(y1), int(x0):int(x1)]
        res = extract_crop_geometry(crop, cfg, np.ones_like(crop, np.uint8), return_debug=True)
        d = res.debug
        axes[r_i, 0].imshow(d["image"], cmap="gray"); axes[r_i, 0].set_title(f"{r['image_id']}\npreprocessed", fontsize=7)
        axes[r_i, 1].imshow(d["image"], cmap="gray"); axes[r_i, 1].imshow(d["structure"], alpha=0.35, cmap="autumn")
        axes[r_i, 1].set_title("arc mask", fontsize=7)
        axes[r_i, 2].imshow(d["response"], cmap="viridis"); axes[r_i, 2].set_title("line response", fontsize=7)
        axes[r_i, 3].imshow(d["image"], cmap="gray")
        ys, xs = np.nonzero(d["skeleton"])
        axes[r_i, 3].plot(xs, ys, ".", ms=1.0, color="cyan"); axes[r_i, 3].set_title("skeleton", fontsize=7)
        axes[r_i, 4].imshow(d["image"], cmap="gray")
        for p in d["paths"]:
            axes[r_i, 4].plot(p[:, 1], p[:, 0], "-", lw=0.9)
        cy, cx = d["winding_center"]
        if np.isfinite(cy):
            axes[r_i, 4].plot([cx], [cy], "o", mfc="none", mec="red", ms=8)
        axes[r_i, 4].set_title(f"paths + winding centre\nq_g={res.q_g:.2f}", fontsize=7)
        for ax in axes[r_i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Figure 2 — Auroral geometry analysis (AGSE on human-confirmed vortex boxes)", fontsize=10)
    plt.tight_layout()
    save(fig, "Figure2_Geometry_Analysis")


def fig3():
    d = pd.read_csv(RES / "phase1_geometry" / "geometry_features_regions.csv")
    feats = ["kappa_hifrac_abs_s2", "kappa_entropy_s2_max", "winding_coverage", "winding_M2",
             "struct_continuity", "topo_n_endpoints"]
    labels = ["high-κ fraction", "κ entropy", "winding\ncoverage", "coverage²·|W|",
              "skeleton\ncontinuity", "endpoints"]
    sets = [("gt_crop", "vortex box", "#f4a261"), ("within_random", "same-image random", "#8ecae6"),
            ("neg_random", "non-vortex random", "#adb5bd")]
    fig, axes = plt.subplots(1, len(feats), figsize=(14, 3.2))
    for ax, f, lab in zip(axes, feats, labels):
        data = [d[d.set == s][f].dropna().to_numpy(float) for s, _, _ in sets]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False)
        for b, (_, _, c) in zip(bp["boxes"], sets):
            b.set_facecolor(c); b.set_alpha(0.85)
        ax.set_xticklabels([s[1] for s in sets], rotation=20, fontsize=6.5)
        ax.set_title(lab, fontsize=8)
    fig.suptitle("Figure 3 — Vortex vs non-vortex geometry (region sets, n=504)", fontsize=10)
    plt.tight_layout()
    save(fig, "Figure3_Vortex_vs_NonVortex_Geometry")


def fig4():
    cfg = load_config("baseline.yaml")
    d = pd.read_csv(RES / "phase3_fusion" / "scored_candidates_medium.csv")
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    iid = "original100_target_T0005"
    if iid not in set(d.image_id):
        iid = d[d.is_positive].image_id.iloc[0]
    sub = d[d.image_id == iid]
    row = ann[ann.image_id == iid].iloc[0]
    g = load_gray(row["path"])
    gt = json.loads(row["box_xyxy"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, col, title in zip(axes, ["sem_score", "geo_score_strict", "S_linear_best"],
                              ["semantic score", "geometry score", "fusion score"]):
        ax.imshow(g, cmap="gray")
        xs = ((sub.xmin + sub.xmax) / 2).to_numpy(float)
        ys = ((sub.ymin + sub.ymax) / 2).to_numpy(float)
        v = sub[col].to_numpy(float)
        sc = ax.scatter(xs, ys, c=v, cmap="inferno", s=45, marker="s")
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        ax.add_patch(Rectangle((gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1], fill=False, ec="lime", lw=2))
        ax.set_title(f"{title}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Figure 4 — Semantic vs geometry vs fusion window responses ({iid}, medium grid)", fontsize=9.5)
    plt.tight_layout()
    save(fig, "Figure4_Semantic_vs_Geometry")


def fig5():
    cov = pd.read_csv(RES / "phase4_proposals" / "coverage.csv")
    summ = pd.read_csv(RES / "phase4_proposals" / "summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, marker, col in [("A_fixed", "o", "#4c72b0"), ("B_geometry", "s", "#dd8452"),
                              ("C_hybrid", "^", "#55a868")]:
        sub = cov[cov.proposal_set == name]
        v = np.sort(sub.oracle_iou.to_numpy())[::-1]
        axes[0].plot(np.arange(1, len(v) + 1) / len(v), v, marker=marker, ms=2, label=name, color=col)
    axes[0].set_xlabel("fraction of images"); axes[0].set_ylabel("Oracle IoU (sorted)")
    axes[0].set_title("(a) Oracle IoU distribution"); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
    for name, col in [("A_fixed", "#4c72b0"), ("B_geometry", "#dd8452"), ("C_hybrid", "#55a868")]:
        sub = summ[summ.proposal_set == name]
        if sub.empty:
            continue
        ks = [20, 50, 100]
        for thr, ls in [(0.3, "--"), (0.5, "-")]:
            vals = [sub[f"recall@{k}_iou{thr}"].iloc[0] for k in ks]
            axes[1].plot(ks, vals, ls, marker="o", ms=3, color=col, label=f"{name} IoU{thr}")
    axes[1].set_xlabel("proposal budget per image"); axes[1].set_ylabel("Recall@K")
    axes[1].set_title("(b) recall at fixed budget (random subsampling)")
    axes[1].legend(fontsize=6); axes[1].grid(alpha=0.3)
    fig.suptitle("Figure 5 — Proposal coverage: fixed windows vs geometry-guided vs hybrid", fontsize=10)
    plt.tight_layout()
    save(fig, "Figure5_Proposal_Coverage")


def fig6():
    cfg = load_config("baseline.yaml")
    det = pd.read_csv(RES / "phase5_refinement" / "refinement_details.csv")
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    paths = dict(zip(ann.image_id, ann.path))
    test = det[(det.split == "test") & det.iou_gt_before.notna()].copy()
    test["gain"] = test.iou_gt_after - test.iou_gt_before
    picks = pd.concat([test.sort_values("gain").tail(2), test.sort_values("gain").head(1)])
    fig, axes = plt.subplots(len(picks), 2, figsize=(7.6, 3.4 * len(picks)))
    axes = np.atleast_2d(axes)
    for i, (_, r) in enumerate(picks.iterrows()):
        g = load_gray(paths[r.image_id])
        for j, (tag, cols) in enumerate([("before", ["xmin_before", "ymin_before", "xmax_before", "ymax_before"]),
                                        ("after", ["xmin_after", "ymin_after", "xmax_after", "ymax_after"])]):
            ax = axes[i, j]
            ax.imshow(g, cmap="gray")
            b = r[cols].to_numpy(float)
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                   ec="red" if tag == "before" else "cyan", lw=2))
            gt = json.loads(ann[ann.image_id == r.image_id].box_xyxy.iloc[0])
            ax.add_patch(Rectangle((gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1], fill=False, ec="lime", lw=1.5))
            iou = r["iou_gt_before"] if tag == "before" else r["iou_gt_after"]
            ax.set_title(f"{r.image_id}\n{tag}: IoU={iou:.2f}", fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Figure 6 — Geometry-aware box refinement (green = GT, red = before, cyan = after)", fontsize=9.5)
    plt.tight_layout()
    save(fig, "Figure6_Refinement")


def fig7():
    met = pd.read_csv(RES / "phase5_refinement" / "endtoend_metrics.csv")
    t = met[met.split == "test"]
    conf = pd.read_csv(RES / "phase3_fusion" / "confound_controls.csv")
    ct = conf[conf.split == "test"]
    systems = [("E0_Semantic_fixed", "semantic (fixed)"), ("E1_Geometry_fixed", "geometry (fixed)"),
               ("E5_Hybrid_fusion", "hybrid+fusion")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(systems)); w = 0.26
    for i, (thr, c) in enumerate([(0.3, "#4c72b0"), (0.5, "#dd8452"), (0.75, "#55a868")]):
        vals = []
        for sid, _ in systems:
            row = t[t.system == sid]
            vals.append(float(row[f"recall@5_iou{thr}"].iloc[0]) if not row.empty else np.nan)
        axes[0].bar(x + (i - 1) * w, vals, w, label=f"IoU≥{thr}", color=c)
        for xi, v in zip(x + (i - 1) * w, vals):
            if np.isfinite(v):
                axes[0].text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels([s[1] for s in systems], fontsize=8)
    axes[0].set_ylabel("Recall@5"); axes[0].set_ylim(0, 1.05); axes[0].legend(fontsize=7)
    axes[0].set_title("(a) end-to-end localisation")
    order = ["SemanticOnly", "StructureAmountOnly", "CenterPriorOnly", "CenterStructureOnly",
             "GeometryOnly", "LinearFusion_a0.75"]
    short = ["semantic", "structure\namount", "centre\nprior", "centre+\nstructure", "geometry\n(full)", "fusion\nα=0.75"]
    vals = [float(ct[ct.method == m]["recall@5_iou0.5"].iloc[0]) if not ct[ct.method == m].empty else np.nan
            for m in order]
    axes[1].bar(np.arange(len(order)), vals, color=["#4c72b0", "#adb5bd", "#adb5bd", "#adb5bd", "#dd8452", "#55a868"])
    for i, v in enumerate(vals):
        if np.isfinite(v):
            axes[1].text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.5)
    axes[1].set_xticks(np.arange(len(order))); axes[1].set_xticklabels(short, fontsize=6.5)
    axes[1].set_ylabel("Recall@5 (IoU≥0.5)"); axes[1].set_ylim(0, 1.0)
    axes[1].set_title("(b) confound controls on identical candidates")
    fig.suptitle("Figure 7 — Main quantitative comparison", fontsize=10)
    plt.tight_layout()
    save(fig, "Figure7_Main_Comparison")


def fig8():
    a1 = pd.read_csv(RES / "ablations" / "A1_feature_groups.csv")
    a2 = pd.read_csv(RES / "ablations" / "A2_scales.csv")
    a3 = pd.read_csv(RES / "ablations" / "A3_text_banks.csv")
    a5 = pd.read_csv(RES / "ablations" / "A5_reliability.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (df, title, col) in zip(axes.ravel(), [
            (a1[a1.split == "test"], "A1 feature-group ablation (R@5 IoU0.5)", "recall@5_iou0.5"),
            (a2[(a2.split == "test")], "A2 patch scale (R@5 IoU0.5)", "recall@5_iou0.5"),
            (a3[a3.split == "test"], "A3 text bank (R@5 IoU0.3)", "recall@5_iou0.3"),
            (a5[a5.split == "test"], "A5 reliability weighting (R@5 IoU0.3)", "recall@5_iou0.3")]):
        labels = [f"{s}" for s in df["setting"]]
        vals = df[col].to_numpy(float)
        ax.bar(np.arange(len(vals)), vals, color="#4c72b0")
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=6)
        ax.set_xticks(np.arange(len(vals))); ax.set_xticklabels(labels, rotation=30, fontsize=6)
        ax.set_title(title, fontsize=8.5); ax.set_ylim(0, 1.0)
    fig.suptitle("Figure 8 — Ablation study (test split)", fontsize=10)
    plt.tight_layout()
    save(fig, "Figure8_Ablation")


def fig9():
    cfg = load_config("baseline.yaml")
    det = pd.read_csv(RES / "phase5_refinement" / "refinement_details.csv")
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    paths = dict(zip(ann.image_id, ann.path))
    test = det[(det.split == "test") & det.iou_gt_before.notna()].copy()
    bad = test.sort_values("iou_gt_before").head(6)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7))
    for ax, (_, r) in zip(axes.ravel(), bad.iterrows()):
        g = load_gray(paths[r.image_id])
        ax.imshow(g, cmap="gray")
        gt = json.loads(ann[ann.image_id == r.image_id].box_xyxy.iloc[0])
        ax.add_patch(Rectangle((gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1], fill=False, ec="lime", lw=1.8))
        b = r[["xmin_before", "ymin_before", "xmax_before", "ymax_before"]].to_numpy(float)
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="red", lw=1.5))
        ax.set_title(f"{r.image_id}  IoU={r['iou_gt_before']:.2f}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Figure 9 — Failure cases (green GT, red top-1 prediction)", fontsize=10)
    plt.tight_layout()
    save(fig, "Figure9_Failure_Cases")


def fig10():
    """Generalisation proxy: batch and FOV-position stratification (not cross-site)."""
    cfg = load_config("baseline.yaml")
    det = pd.read_csv(RES / "phase5_refinement" / "refinement_details.csv")
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    det = det[(det.split == "test") & det.iou_gt_before.notna()].copy()
    det["batch"] = det.image_id.map(dict(zip(ann.image_id, ann.batch)))
    box_audit = pd.read_csv(Path(cfg["paths"]["out_data"]) / "annotations" / "box_audit.csv")
    off = dict(zip(box_audit.image_id, box_audit.center_offset_frac))
    det["radial"] = det.image_id.map(off)
    det = det.dropna(subset=["radial"])
    det["region"] = np.where(det.radial <= 0.5, "FOV centre", "FOV edge")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, col in zip(axes, ["batch", "region"]):
        grp = det.groupby(col)["iou_gt_before"]
        vals = grp.mean(); ns = grp.size()
        ax.bar(np.arange(len(vals)), vals.to_numpy(), color="#4c72b0")
        for i, (v, n) in enumerate(zip(vals.to_numpy(), ns.to_numpy())):
            ax.text(i, v + 0.01, f"{v:.2f}\n(n={n})", ha="center", fontsize=7)
        ax.set_xticks(np.arange(len(vals))); ax.set_xticklabels(list(vals.index), fontsize=8)
        ax.set_ylabel("mean best IoU@5"); ax.set_ylim(0, 1.0)
        ax.set_title(f"by {col}", fontsize=9)
    fig.suptitle("Figure 10 — Within-dataset generalisation proxy (test split; NOT cross-site)", fontsize=9.5)
    plt.tight_layout()
    save(fig, "Figure10_Generalisation")


def main():
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); fig8(); fig9(); fig10()
    print("FIGURES_OK")


if __name__ == "__main__":
    main()
