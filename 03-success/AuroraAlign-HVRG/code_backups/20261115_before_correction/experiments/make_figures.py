"""Figures for HVRG (real measured results only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import P, ensure_dirs  # noqa: E402
from visualization.style import save  # noqa: E402

R = ROOT / "results"


def architecture(out):
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")
    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                    fc=color, ec="k", lw=0.8, alpha=0.85))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5)
    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=9, lw=0.8, color="#333"))
    box(0.2, 3.2, 2.0, 1.0, "frozen Qwen3-VL-4B\nASI global observation\n→ C_G", "#cfe8ff")
    box(0.2, 0.7, 2.0, 1.0, "candidate patch +\ncontext crop", "#e3f2fd")
    box(2.7, 3.2, 2.0, 1.0, "global caption\nC_G (text)", "#fff3e0")
    box(2.7, 0.7, 2.0, 1.0, "4B local observer\nL / C / H prompts", "#fff3e0")
    box(5.2, 3.2, 1.7, 1.0, "Embedding-2B\nE_T(C_G)", "#e8f5e9")
    box(5.2, 0.7, 1.7, 1.0, "Embedding-2B\nE_T(C_L/C/H)", "#e8f5e9")
    box(7.4, 3.2, 1.8, 1.0, "D8 visual baseline\ns_base (frozen)", "#f3e5f5")
    box(7.4, 0.7, 1.8, 1.0, "caption–text\ncompatibility s_desc", "#f3e5f5")
    box(9.6, 2.0, 1.4, 1.0, "reliability\ngate g_i", "#fff9c4")
    box(11.1, 2.0, 0.8, 1.0, "re-rank", "#eeeeee")
    arrow(2.2, 3.7, 2.7, 3.7); arrow(2.2, 1.2, 2.7, 1.2)
    arrow(4.7, 3.7, 5.2, 3.7); arrow(4.7, 1.2, 5.2, 1.2)
    arrow(6.9, 3.7, 7.4, 3.7); arrow(6.9, 1.2, 7.4, 1.2)
    arrow(9.2, 3.5, 9.6, 2.6); arrow(9.2, 1.5, 9.6, 2.2)
    arrow(11.0, 2.5, 11.1, 2.5)
    ax.text(9.4, 3.35, "s = s_base + g λ s_desc", fontsize=7)
    ax.set_title("AuroraAlign-HVRG: hierarchical visual reasoning-guided grounding", fontsize=9)
    save(fig, out / "F1_architecture.png")


def example_figure(out):
    p = P()
    Gp = p["out_global"] / "global_captions.csv"
    Wp = p["out_patch"] / "patch_captions.csv"
    if not Gp.exists() or not Wp.exists():
        return
    G = pd.read_csv(Gp); W = pd.read_csv(Wp)
    man = pd.read_csv(p["out_manifests"] / "region_manifest.csv").set_index("image_id")
    iid = G.image_id.iloc[0]
    r = man.loc[iid]
    from PIL import Image
    img = Image.open(r["original_image"]).convert("RGB")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    axes[0].imshow(img); axes[0].set_title("ASI image", fontsize=8)
    if r["label"] == 1:
        import json
        b = json.loads(r["box_xyxy"])
        axes[0].add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                    fill=False, ec="lime", lw=1.2))
    axes[0].axis("off")
    axes[1].axis("off")
    axes[1].text(0.02, 0.98, "GLOBAL\n" + str(G[G.image_id == iid].global_description.iloc[0]),
                 va="top", wrap=True, fontsize=6.5)
    sub = W[(W.image_id == iid) & (W.condition == "H")]
    txt = "HIERARCHICAL (H)\n" + (str(sub.local_description.iloc[0]) if len(sub) else "n/a")
    axes[2].axis("off")
    axes[2].text(0.02, 0.98, txt, va="top", wrap=True, fontsize=6.5)
    fig.suptitle(f"Example captions for {iid}", fontsize=9)
    fig.tight_layout()
    save(fig, out / "F2_caption_examples.png")


def rerank_figures(out):
    A = R / "phase6/reranking_summary.csv"
    if not A.exists():
        return
    A = pd.read_csv(A)
    def g(setting, method):
        s = A[(A.setting == setting) & (A.method == method)]
        return float(s["recall@5_iou0.5_mean"].iloc[0]) if len(s) else np.nan
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    methods = ["H0", "H1", "H2", "H3", "H4"]
    axes[0].bar(methods, [g("A", m) for m in methods], color="#42a5f5")
    axes[0].set_ylabel("R@5 @ IoU>=0.5"); axes[0].set_title("(a) Setting A: caption-only")
    methods_b = ["H0", "H5", "H6", "H7", "H8", "H9", "H10", "H11"]
    axes[1].bar(methods_b, [g("B", m) for m in methods_b], color="#66bb6a")
    axes[1].set_ylabel("R@5 @ IoU>=0.5"); axes[1].set_title("(b) Setting B: D8 + caption")
    fig.tight_layout()
    save(fig, out / "F6_reranking.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    vals = [g("B", "H7"), g("B", "H8"), g("B", "H9"), g("B", "H10")]
    ax.bar(["H7\nreal", "H8\nshuffled L", "H9\nshuffled H", "H10\ngeneric"], vals)
    ax.set_ylabel("R@5 @ IoU>=0.5"); ax.set_title("real vs control descriptions")
    fig.tight_layout()
    save(fig, out / "F7_real_vs_control.png")


def coverage_fig(out):
    f = R / "phase1/topN_oracle.csv"
    if not f.exists():
        return
    T = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    d = T[T.budget != "full"]
    ax.plot(d.budget.astype(int), d["coverage0.5"], marker="o", label="R@5 coverage")
    ax.plot(d.budget.astype(int), d["coverage0.75"], marker="s", label="IoU>=0.75")
    ax.axhline(float(T[T.budget == "full"]["coverage0.5"].iloc[0]), color="k", ls=":", label="full")
    ax.set_xlabel("4B caption budget N"); ax.set_ylabel("coverage")
    ax.legend(fontsize=7); ax.set_title("Top-N candidate coverage")
    fig.tight_layout()
    save(fig, out / "F3_topn_coverage.png")


def cost_fig(out):
    f = R / "inference_cost.csv"
    if not f.exists():
        return
    C = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    ax.bar(C.stage, C.seconds / 60.0)
    ax.set_ylabel("generation minutes")
    ax.set_title("frozen 4B inference cost")
    fig.tight_layout()
    save(fig, out / "F9_cost.png")


def heatmap_fig(out):
    f = ROOT / "data/caption_embeddings/global_emb.npz"
    if not f.exists():
        return
    z = np.load(f, allow_pickle=True)
    E = z["emb"][:24]
    T = np.load(ROOT / "data/image_embeddings/text_emb.npy")
    S = E @ T.T
    man = pd.read_csv(ROOT / "data/manifests/text_manifest.csv")
    order = list(np.where(man.polarity == "positive")[0]) + list(np.where(man.polarity == "negative")[0])
    S = S[:, order]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    im = ax.imshow(S, aspect="auto", cmap="viridis")
    ax.axvline(len(man[man.polarity == "positive"]) - 0.5, color="w", lw=1)
    ax.set_xlabel("112 scientific texts (positive | negative)")
    ax.set_ylabel("global caption")
    ax.set_title("caption–text cosine similarity")
    plt.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    save(fig, out / "F5_alignment_heatmap.png")


def gate_fig(out):
    f = ROOT / "results/phase7/gate_diagnostics.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    g = d.groupby("gate")["auc"].mean()
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    ax.bar(g.index, g.values)
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_ylabel("AUC vs improvement label")
    ax.set_title("reliability gate diagnostic")
    fig.tight_layout()
    save(fig, out / "F8_gate.png")


def failure_fig(out):
    f = ROOT / "results/phase6/reranking_per_image.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    h0 = d[(d.setting == "B") & (d.method == "H0") & (d.is_positive == 1)].set_index(["fold", "image_id"])
    h7 = d[(d.setting == "B") & (d.method == "H7") & (d.is_positive == 1)].set_index(["fold", "image_id"])
    both = pd.concat([h0.best_iou.rename("h0"), h7.best_iou.rename("h7")], axis=1).dropna()
    fixed = both[(both.h0 < 0.5) & (both.h7 >= 0.5)].head(2)
    deg = both[(both.h0 >= 0.5) & (both.h7 < 0.5)].head(2)
    cases = [(i, "fixed") for i in fixed.index] + [(i, "degraded") for i in deg.index]
    if not cases:
        a = d[(d.setting == "A") & (d.method == "H0") & (d.is_positive == 1)].set_index(["fold", "image_id"])["best_iou"]
        h = d[(d.setting == "A") & (d.method == "H4") & (d.is_positive == 1)].set_index(["fold", "image_id"])["best_iou"]
        bb = pd.concat([a.rename("h0"), h.rename("h4")], axis=1).dropna()
        bb["diff"] = bb.h4 - bb.h0
        cases = [(i, "H4 degraded") for i in bb.sort_values("diff").head(2).index]
    if not cases:
        return
    from PIL import Image
    import json
    man = pd.read_csv(ROOT / "data/manifests/region_manifest.csv").set_index("image_id")
    fig, axes = plt.subplots(1, len(cases), figsize=(3.2 * len(cases), 3.2))
    if len(cases) == 1:
        axes = [axes]
    for ax, (idx, tag) in zip(axes, cases):
        iid = idx[1]
        r = man.loc[iid]
        ax.imshow(Image.open(r["original_image"]).convert("L"), cmap="gray")
        b = json.loads(r["box_xyxy"])
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                               fill=False, ec="lime", lw=1.2))
        ax.set_title(f"{tag}: {iid}", fontsize=6.5)
        ax.axis("off")
    fig.tight_layout()
    save(fig, out / "F10_failure_cases.png")


def condition_fig(out):
    f = ROOT / "results/phase6/reranking_summary.csv"
    if not f.exists():
        return
    A = pd.read_csv(f)
    def g(m):
        s = A[(A.setting == "A") & (A.method == m)]
        return float(s["recall@5_iou0.5_mean"].iloc[0]) if len(s) else np.nan
    methods = ["H0", "H2", "H3", "H4"]
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    ax.bar(["H0", "H2", "H3", "H4"], [g(m) for m in methods])
    ax.set_ylabel("R@5 @ IoU>=0.5"); ax.set_title("caption condition (Setting A)")
    fig.tight_layout()
    save(fig, out / "F4_conditions.png")


def main():
    p = ensure_dirs()
    out = p["out_figures"]
    architecture(out)
    example_figure(out)
    coverage_fig(out)
    condition_fig(out)
    rerank_figures(out)
    cost_fig(out)
    heatmap_fig(out)
    gate_fig(out)
    failure_fig(out)
    print("FIGURES_OK")


if __name__ == "__main__":
    main()


