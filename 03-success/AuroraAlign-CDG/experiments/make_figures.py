"""Figures 1, 6, 7, 8 of the CDG report (architecture, metric, prototype, failures)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdg_utils.common import P, ensure_dirs, load_config  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from evaluation.localize import EvalCache  # noqa: E402
from evaluation.metrics import iou  # noqa: E402
from models.differential_scorer import DifferentialScorer  # noqa: E402
from models.low_rank_metric import LowRankMetric  # noqa: E402
from visualization.style import save  # noqa: E402


def architecture(out):
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                    fc=color, ec="k", lw=0.8, alpha=0.85))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)
    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=10, lw=0.8, color="#333"))
    box(0.2, 3.2, 1.8, 1.0, "frozen Qwen3-VL\nregion embedding v", "#cfe8ff")
    box(0.2, 0.8, 1.8, 1.0, "frozen Qwen3-VL\ntext embedding t", "#cfe8ff")
    box(2.6, 3.2, 1.7, 1.0, "candidate-conditioned\nreference r_i", "#ffe0b2")
    box(2.6, 0.8, 1.7, 1.0, "text contrast\nt+ − t−", "#ffe0b2")
    box(4.9, 3.2, 1.5, 1.0, "visual diff\nΔv = v − r_i", "#e8f5e9")
    box(4.9, 0.8, 1.5, 1.0, "text diff Δt", "#e8f5e9")
    box(7.0, 2.0, 1.6, 1.0, "low-rank metric\nM = I + Q diag(a) Qᵀ", "#f3e5f5")
    box(9.2, 2.0, 1.2, 1.0, "score\nfusion", "#fff9c4")
    box(10.7, 2.0, 1.1, 1.0, "optional\nXYWH", "#eeeeee")
    arrow(2.0, 3.7, 2.6, 3.7); arrow(2.0, 1.3, 2.6, 1.3)
    arrow(4.3, 3.7, 4.9, 3.7); arrow(4.3, 1.3, 4.9, 1.3)
    arrow(6.4, 3.5, 7.0, 3.0); arrow(6.4, 1.5, 7.0, 2.0)
    arrow(8.6, 2.5, 9.2, 2.5); arrow(10.4, 2.5, 10.7, 2.5)
    ax.text(0.2, 4.6, "base score branch: s_base = f(v, t) — kept as semantic anchor",
            fontsize=8, color="#555")
    ax.text(9.2, 3.3, "s = s_base + λ z(ΔvᵀMΔt)", fontsize=7)
    ax.set_title("AuroraAlign-CDG: candidate-conditioned cross-modal differential grounding", fontsize=9)
    save(fig, out / "F1_architecture.png")


def metric_fig(out):
    m = LowRankMetric(2048, 16)
    with __import__("torch").no_grad():
        m.theta.fill_(0.8)
    ev = m.eigenvalues().detach().numpy()
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar(range(len(ev)), ev, color="#7e57c2")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("low-rank component j"); ax.set_ylabel("1 + a_j")
    ax.set_title(f"eigenvalues of M (condition number {m.condition_number():.2f})")
    fig.tight_layout()
    save(fig, out / "F6_metric_eigenvalues.png")


def prototype_fig(out):
    A = pd.read_csv(ROOT / "results/phase2/method_aggregate.csv")
    B = pd.read_csv(ROOT / "results/phase0b/baseline_summary.csv").set_index("method")
    def a(ref, text):
        s = A[(A.ref == ref) & (A.text == text) & (A.variant == "raw")]
        return float(s["recall@5_iou0.5"].mean())
    labels = ["E0 frozen", "T1 spiral", "T2 audit", "T3 random", "T4 prototype", "E3 trained proto"]
    vals = [a("R0", "T0"), a("R0", "T1_spiral"), a("R0", "T2"), a("R0", "T3_seed0"),
            a("R0", "T4"), float(B.loc["E3", "recall@5_iou0.5_mean"])]
    colors = ["#90a4ae", "#80cbc4", "#80cbc4", "#ffb74d", "#66bb6a", "#43a047"]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.bar(labels, vals, color=colors)
    ax.axhline(a("R0", "T0"), color="k", ls=":", lw=0.8)
    ax.set_ylabel("R@5 @ IoU>=0.5"); ax.set_title("text contrasts vs non-language prototype")
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    save(fig, out / "F7_vs_prototype.png")


def failure_fig(data, cache, out):
    cfg = load_config("evaluation")
    sc = DifferentialScorer(data.text_t[data.pos_cols], data.text_t[data.neg_cols])
    c = cache.get(0, "test")
    picks = []
    man = data.man.set_index("image_id")
    for iid, gts in c["gt"].items():
        rows = c["rows"][iid]
        boxes = c["boxes"][rows]
        s = sc.base_score(c["emb"][rows])
        from data.candidates import topk_boxes
        bx, _ = topk_boxes(boxes, s, k=5, iou=float(cfg["evaluation"]["nms_iou"]))
        best = max((iou(b, gts[0]) for b in bx), default=0.0)
        oracle = max(iou(b, gts[0]) for b in boxes)
        if oracle >= 0.5 and best < 0.2:
            picks.append((iid, best, oracle, bx, gts[0]))
    picks = picks[:4]
    if not picks:
        return
    from PIL import Image
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7.0))
    for ax, (iid, best, oracle, bx, gt) in zip(axes.ravel(), picks):
        ax.imshow(Image.open(man.loc[iid, "original_image"]).convert("L"), cmap="gray")
        ax.add_patch(Rectangle((gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1],
                               fill=False, ec="lime", lw=1.2, ls="--"))
        for rank, b in enumerate(bx):
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                   fill=False, ec="red" if rank == 0 else "orange", lw=1.0))
        ax.set_title(f"{iid}\nBest@5 {best:.2f} | Oracle {oracle:.2f}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("ranking failures: correct candidate exists (Oracle>=0.5) but Top-5 misses "
                 "(green GT, red top-1, orange 2-5)", fontsize=8)
    fig.tight_layout()
    save(fig, out / "F8_failure_cases.png")


def main():
    p = ensure_dirs()
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, load_config("evaluation"))
    architecture(p["out_figures"])
    metric_fig(p["out_figures"])
    prototype_fig(p["out_figures"])
    failure_fig(data, cache, p["out_figures"])
    print("EXTRA_FIGURES_OK")


if __name__ == "__main__":
    main()
