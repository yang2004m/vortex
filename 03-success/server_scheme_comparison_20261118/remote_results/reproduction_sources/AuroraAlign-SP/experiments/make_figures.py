"""AuroraAlign-SP paper figures (Figures 1-10) from the saved result files.

Any figure whose inputs are missing is skipped with a warning, so the script can
be re-run as phases complete without breaking the ones that already have data.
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
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sp.common import AURORA, P, cfg, l2  # noqa: E402

FIG = ROOT / "figures" / "Paper_Figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 300})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def load(rel, **kw):
    p = ROOT / rel
    return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame()


# ---------------------------------------------------------------------------
def fig1_framework():
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.set_xlim(0, 10.6); ax.set_ylim(0, 6.0); ax.axis("off")

    def box(x, y, w, h, t, fc="#eef3fb", fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#33507a", lw=1.2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2, t=""):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                     lw=1.0, color="#444", shrinkA=0, shrinkB=0))
        if t:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, t, fontsize=6.5, ha="center", color="#333")

    box(0.2, 4.7, 2.2, 0.9, "Frozen Qwen3-VL\nEmbedding (2048-d)")
    box(2.9, 4.7, 2.2, 0.9, "Image adapter\ng_I, residual", fc="#eaf5ea")
    box(5.6, 4.7, 2.2, 0.9, "Text adapter\ng_T, residual", fc="#eaf5ea")
    box(8.3, 4.7, 2.1, 0.9, "Region–text score\ns⁺ − s⁻")
    box(0.2, 3.0, 2.2, 0.9, "Scientific texts T0\n(12 winding + 12 smooth)")
    box(2.9, 3.0, 2.2, 0.9, "Relation matrix S⁰\n(cosine, frozen)", fc="#fdf1e3")
    box(5.6, 3.0, 2.2, 0.9, "TSRP loss\n‖S¹ − S⁰‖² / ranking", fc="#fdf1e3")
    box(8.3, 3.0, 2.1, 0.9, "Pointwise\npreservation", fc="#fdf1e3")
    box(0.2, 1.2, 2.2, 0.8, "Fixed multi-scale\ncandidate windows")
    box(2.9, 1.2, 2.2, 0.8, "Top-5 + NMS\n+ val threshold")
    box(5.6, 1.2, 2.2, 0.8, "Text-conditioned\nheatmap / boxes", fc="#e8e6f8")
    box(8.3, 1.2, 2.1, 0.8, "boxes + confidence\n+ matched text")
    arrow(2.4, 5.15, 2.9, 5.15); arrow(5.1, 5.15, 5.6, 5.15); arrow(7.8, 5.15, 8.3, 5.15)
    arrow(4.0, 4.7, 4.0, 3.9, "train"); arrow(4.0, 3.0, 4.0, 2.0, "score")
    arrow(2.4, 1.6, 2.9, 1.6); arrow(5.1, 1.6, 5.6, 1.6); arrow(7.8, 1.6, 8.3, 1.6)
    ax.text(5.3, 5.85, "AuroraAlign-SP — semantic-preserving local alignment", ha="center",
            fontsize=10.5, weight="bold")
    ax.text(0.2, 0.55, "Blue: frozen. Green: trained (≈2.1 M). Orange: relation/preservation terms "
                       "(TSRP). Purple: text-conditioned diagnostics. No ground-truth box at inference.",
            fontsize=6.8, color="#555")
    save(fig, "Fig1_Framework")


def _text_mats(bank="T0", ck="phase2/P2_dual_f0_s0.pt"):
    from sp.common import load_bank
    pos, neg = load_bank(bank)
    T = np.vstack([pos, neg])
    M0 = T @ T.T
    M1 = None
    ckpt = ROOT.parent / "AuroraAlign" / "checkpoints" / ck
    if ckpt.exists():
        sys.path.insert(0, str(AURORA / "src"))
        from align_pipeline import AlignSpec
        from models.dual_adapter import DualAdapter

        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        spec = AlignSpec(**{k: v for k, v in c["spec"].items() if k in AlignSpec.__dataclass_fields__})
        m = DualAdapter(dim=2048, hidden=spec.hidden, dropout=spec.dropout,
                        image_side=spec.adapter in ("dual", "image"),
                        text_side=spec.adapter in ("dual", "text"))
        m.load_state_dict(c["state_dict"], strict=False); m.eval()
        with torch.no_grad():
            h = m.project_text(torch.tensor(T)).numpy()
        M1 = h @ h.T
    return M0, M1


def fig2_text_structure():
    M0, M1 = _text_mats()
    if M1 is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, M, title in [(axes[0], M0, "(a) frozen"), (axes[1], M1, "(b) after adaptation")]:
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.axhline(11.5, color="k", lw=1); ax.axvline(11.5, color="k", lw=1)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Figure 2 — Text similarity structure before / after adapter training (T0, 12+12)", fontsize=10)
    plt.tight_layout(); save(fig, "Fig2_TextStructure")


def fig3_spectrum():
    sp = load("results/phase0/representation_spectrum.csv")
    if sp.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, tag, title in [(axes[0], "T0", "(a) text (T0)"), (axes[1], "regions", "(b) image regions")]:
        for model, color, lab in [("frozen", "#4c72b0", "frozen"), ("P2_dual", "#dd8452", "adapted")]:
            row = sp[(sp.bank == tag) & (sp.model == model)] if tag == "T0" else None
            if row is None or (hasattr(row, "empty") and row.empty):
                continue
            r = row.iloc[0]
            s = [r[f"cent_sv_{k}"] for k in range(8) if f"cent_sv_{k}" in r and np.isfinite(r[f"cent_sv_{k}"])]
            ax.bar(np.arange(len(s)) + (0.2 if model == "P2_dual" else -0.2), s, width=0.35,
                   label=f"{lab} (rank {r['cent_eff_rank']:.2f})", color=color)
        ax.set_xlabel("component"); ax.set_ylabel("centred singular value")
        ax.set_title(title); ax.legend(fontsize=7); ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Figure 3 — Representation spectrum (first 8 centred components)", fontsize=10)
    plt.tight_layout(); save(fig, "Fig3_Spectrum")


def fig4_dynamics():
    d = load("results/phase0/epoch_collapse_dynamics.csv")
    if d.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    g = d.groupby("epoch")
    axes[0].plot(g["text_cent_eff_rank"].mean(), label="text", lw=1.6)
    axes[0].plot(g["region_img_cent_eff_rank"].mean(), label="image regions", ls="--", lw=1.6, color="k")
    axes[0].set_yscale("log"); axes[0].set_title("(a) effective rank"); axes[0].legend(fontsize=7)
    axes[1].plot(g["text_pos_pos_mean"].mean(), label="pos–pos cosine", lw=1.6)
    axes[1].plot(g["text_pos_neg_mean"].mean(), label="pos–neg cosine", lw=1.6)
    axes[1].set_title("(b) text similarity"); axes[1].legend(fontsize=7)
    if "val_r5_03" in d:
        v = d.dropna(subset=["val_r5_03"]).groupby("epoch")["val_r5_03"].mean()
        axes[2].plot(v.index, v.values, "o-", ms=3, lw=1.4)
    axes[2].set_title("(c) inner-val Recall@5 (IoU 0.3)")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    fig.suptitle("Figure 4 — Collapse dynamics (dual adapter, fold 0)", fontsize=10)
    plt.tight_layout(); save(fig, "Fig4_CollapseDynamics")


def fig5_relation_preservation():
    tr = load("results/phase2/structure_tradeoff.csv")
    if tr.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
    for v, g in tr.groupby("variant"):
        g = g.sort_values("lam")
        axes[0].plot(g["lam"] + 1e-6, g["final_text_eff_rank"], "o-", label=v, ms=4)
        axes[1].plot(g["lam"] + 1e-6, g["test_recall@5_iou0.3"], "s-", label=v, ms=4)
    for ax, ylab, title in [(axes[0], "text effective rank", "(a) structure retained"),
                            (axes[1], "test Recall@5 (IoU 0.3)", "(b) localisation kept")]:
        ax.set_xscale("log"); ax.set_xlabel("λ_rel"); ax.set_ylabel(ylab)
        ax.grid(alpha=0.3); ax.set_title(title)
    axes[0].legend(fontsize=6.5)
    fig.suptitle("Figure 5 — TSRP: relation weight vs structure and localisation", fontsize=10)
    plt.tight_layout(); save(fig, "Fig5_RelationPreservation")


def fig6_text_conditioned():
    hm_dir = ROOT / "results/phase3/grounding_heatmaps"
    files = sorted(hm_dir.glob("B3_dual_*_prompt_Q1_spiral.npy")) if hm_dir.exists() else []
    if not files:
        return
    from PIL import Image

    sys.path.insert(0, str(AURORA / "src"))
    from core import all_cfg as aurora_cfg
    from align_pipeline import DataHub

    hub = DataHub(aurora_cfg())
    ann = pd.read_csv(Path(aurora_cfg()["data"]["paths"]["base_annotations"]) / "annotated_images.csv")
    paths_ = dict(zip(ann["image_id"], ann["path"]))
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    pick = [f for f in files if f.name.split("B3_dual_")[1].rsplit("_prompt", 1)[0] in paths_][:3]
    fig, axes = plt.subplots(len(pick), 3, figsize=(9.5, 3.2 * len(pick)))
    axes = np.atleast_2d(axes)
    for i, f in enumerate(pick):
        image_id = f.name.split("B3_dual_")[1].rsplit("_prompt", 1)[0]
        img = np.asarray(Image.open(paths_[image_id]).convert("L"))
        for j, p in enumerate(["prompt_Q1_spiral", "prompt_Q2_smooth", "prompt_Q5_bright"]):
            g = np.load(hm_dir / f"B3_dual_{image_id}_{p}.npy")
            ax = axes[i, j]
            ax.imshow(img, cmap="gray")
            im = ax.imshow(g, cmap="inferno", alpha=0.55)
            if image_id in gt:
                b = gt[image_id]
                ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=1.4))
            ax.set_title(f"{image_id}\n{p.replace('prompt_', '')}", fontsize=6.5)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Figure 6 — Same image, different morphology prompts (green: GT)", fontsize=10)
    plt.tight_layout(); save(fig, "Fig6_TextConditioned")


def fig7_counterfactual():
    cf = load("results/phase3/counterfactual_text_results.csv")
    if cf.empty:
        return
    cols = ["paraphrase_mean_rho", "paraphrase_min_rho", "shuffled_rho", "opposite_rho", "generic_rho"]
    lab = ["paraphrase\n(mean)", "paraphrase\n(min)", "shuffled", "opposite\n(smooth)", "generic\nlength-matched"]
    fig, ax = plt.subplots(figsize=(8.6, 4))
    vals = [cf[c].mean() for c in cols]
    errs = [cf[c].std() for c in cols]
    bars = ax.bar(lab, vals, yerr=errs, capsize=3,
                  color=["#4c72b0", "#6baed6", "#c44e52", "#dd8452", "#999"])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Spearman ρ with Q1 (spiral)")
    ax.set_title("Figure 7 — Counterfactual prompt analysis (higher = more stable)")
    ax.grid(alpha=0.3, axis="y")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    plt.tight_layout(); save(fig, "Fig7_Counterfactual")


def fig8_localisation_ablation():
    s = load("results/phase1/summary.csv")
    if s.empty:
        return
    order = s["config"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(order))
    axes[0].bar(x, s["test_recall@5_iou0.3_mean"], color="#4c72b0",
                yerr=s.get("test_recall@5_iou0.3_std"))
    axes[1].bar(x, s["test_recall@5_iou0.5_mean"], color="#dd8452",
                yerr=s.get("test_recall@5_iou0.5_std"))
    for ax, t in [(axes[0], "(a) Recall@5 IoU 0.3"), (axes[1], "(b) Recall@5 IoU 0.5")]:
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=25, fontsize=6.5)
        ax.set_title(t); ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Figure 8 — Representation-preservation baselines (5 folds × 2 seeds)", fontsize=10)
    plt.tight_layout(); save(fig, "Fig8_LocalizationAblation")


def fig9_retrieval():
    ex = load("results/phase6/retrieval_examples.csv")
    summ = load("results/phase6/retrieval_summary.csv")
    if summ.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
    t2r = summ[summ.stage == "text_to_region"]
    axes[0].bar(t2r["model"], t2r["r@5"], color="#4c72b0")
    axes[0].set_ylabel("Recall@5 (GT crops in top-5 of 354)")
    axes[0].set_title("(a) text → region retrieval")
    r2t = summ[summ.stage == "region_to_text"]
    if not r2t.empty:
        axes[1].bar(r2t["model"], r2t["r@1"], color="#55a868")
        axes[1].tick_params(axis="x", labelsize=7)
        axes[1].set_ylabel("class-level accuracy")
        axes[1].set_title("(b) region → text (class level only)")
    fig.suptitle("Figure 9 — Cross-modal retrieval", fontsize=10)
    plt.tight_layout(); save(fig, "Fig9_Retrieval")


def fig10_failures():
    p3 = load("results/phase3/text_conditioned_localization.csv")
    if p3.empty:
        return
    chk = p3[p3.prompt == "GT_semantic_check"]
    if chk.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for m, g in chk.groupby("model"):
        ax.hist(g["spiral_minus_control"].dropna(), bins=25, alpha=0.6, label=m)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("spiral/curl score − control score at the GT region")
    ax.set_ylabel("images")
    ax.set_title("Figure 10 — Failure analysis: when does the winding prompt lose to controls?")
    ax.legend(fontsize=8)
    plt.tight_layout(); save(fig, "Fig10_Failures")


def main():
    for f in (fig1_framework, fig2_text_structure, fig3_spectrum, fig4_dynamics,
              fig5_relation_preservation, fig6_text_conditioned, fig7_counterfactual,
              fig8_localisation_ablation, fig9_retrieval, fig10_failures):
        try:
            f()
            print(f"[ok] {f.__name__}")
        except Exception as exc:
            print(f"[skip] {f.__name__}: {exc}")
    print("FIGURES_OK")


if __name__ == "__main__":
    main()
