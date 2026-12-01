"""ECPR figures from actual result files."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecpr_utils.common import P  # noqa: E402

OUT = ROOT / "figures"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def arch():
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axis("off")
    boxes = [(0.02, 0.55, "354 ASI images\n150 pos / 204 neg", "#dbeafe"),
             (0.02, 0.12, "D8 prototype\n(frozen baseline)", "#fde68a"),
             (0.27, 0.55, "Top-10 D8 candidates\nper image", "#e0e7ff"),
             (0.27, 0.12, "Sparse graph\n18 edges / image", "#e0e7ff"),
             (0.52, 0.55, "Qwen3-VL-4B\npairwise teacher", "#fecaca"),
             (0.52, 0.12, "A/B swap\norder control", "#fecaca"),
             (0.77, 0.55, "BT / win-count\n+ D8 anchor", "#bbf7d0"),
             (0.77, 0.12, "Gate 1/2\nbefore full CV", "#fbcfe8")]
    for x, y, t, c in boxes:
        ax.add_patch(plt.Rectangle((x, y), 0.2, 0.28, facecolor=c, edgecolor="#334155"))
        ax.text(x + 0.1, y + 0.14, t, ha="center", va="center", fontsize=9)
    arrows = [((0.22, 0.69), (0.27, 0.69)), ((0.22, 0.26), (0.27, 0.26)),
              ((0.37, 0.55), (0.37, 0.40)), ((0.47, 0.69), (0.52, 0.69)),
              ((0.47, 0.26), (0.52, 0.26)), ((0.72, 0.69), (0.77, 0.69)),
              ((0.87, 0.55), (0.87, 0.40))]
    for a, b in arrows:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#334155"))
    ax.set_title("AuroraAlign-ECPR: evidence-constrained pairwise ranking")
    save(fig, "F1_architecture.png")


def mode_fig():
    M = pd.read_csv(ROOT / "results/phase3/mode_accuracy.csv")
    d = M[M["mode"].isin(["neutral", "direct", "knowledge"])]
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    ax.bar(d["mode"], d.accuracy, color=["#94a3b8", "#60a5fa", "#f97316"])
    ax.axhline(0.765, color="black", ls="--", lw=1, label="D8 pseudo preference")
    ax.set_ylim(0, 1); ax.set_ylabel("accuracy on decisive pairs")
    ax.legend(fontsize=8); ax.set_title("teacher preference (AB only)")
    save(fig, "F3_mode_accuracy.png")


def order_fig():
    O = pd.read_csv(ROOT / "results/phase3/order_consistency.csv")
    g = O.groupby("mode")[["consistent", "flip"]].mean().reindex(["neutral", "direct", "knowledge", "evidence"]).dropna()
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    x = np.arange(len(g))
    ax.bar(x - 0.18, g.consistent, 0.36, label="consistent", color="#16a34a")
    ax.bar(x + 0.18, g.flip, 0.36, label="flip", color="#dc2626")
    ax.set_xticks(x); ax.set_xticklabels(g.index)
    ax.set_ylim(0, 1); ax.set_ylabel("rate"); ax.legend(fontsize=8)
    ax.set_title("A/B order consistency")
    save(fig, "F4_order_bias.png")


def graph_fig():
    G = pd.read_csv(ROOT / "results/phase5/graph_ranking_results.csv")
    d = G[G.method.isin(["D8", "win_count", "BT", "BT+D8"])].drop_duplicates("method")
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    ax.bar(d.method, d["recall@5_iou0.5"], color=["#111827", "#22c55e", "#f59e0b", "#3b82f6"])
    ax.set_ylim(0, 0.7); ax.set_ylabel("R@5 @ IoU>=0.5")
    ax.set_title("development graph ranking (30 positives)")
    save(fig, "F5_graph_ranking.png")


def unc_fig():
    U = pd.read_csv(ROOT / "results/phase6/uncertainty_ablation.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(U.variant, U["recall@5_iou0.5"], color="#8b5cf6")
    ax.set_ylim(0, 0.65); ax.set_ylabel("R@5 @ 0.5"); ax.tick_params(axis="x", rotation=20)
    ax.set_title("tie / uncertainty / order ablation")
    save(fig, "F6_uncertainty.png")


def cost_fig():
    c = json.loads((ROOT / "results/phase9/cost.json").read_text())
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.bar(["calls", "seconds", "peak GB"], [c["calls"], c["seconds"], c["peak_gb"]],
           color=["#64748b", "#0ea5e9", "#f97316"])
    ax.set_title("probe cost (4140 comparisons)")
    for i, v in enumerate([c["calls"], c["seconds"], c["peak_gb"]]):
        ax.text(i, v, f"{v:.0f}" if i < 2 else f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    save(fig, "F7_cost.png")


def gate_fig():
    fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.axis("off")
    gates = [("G0", "pass", "#16a34a"), ("G1", "fail", "#dc2626"), ("G2", "fail", "#dc2626"),
             ("G3", "fail", "#dc2626"), ("G4", "fail", "#dc2626"),
             ("G5", "not run", "#94a3b8"), ("G6", "not run", "#94a3b8")]
    for i, (n, s, c) in enumerate(gates):
        ax.add_patch(plt.Rectangle((i * 0.13 + 0.02, 0.25), 0.11, 0.4, facecolor=c, alpha=0.85))
        ax.text(i * 0.13 + 0.075, 0.45, f"{n}\n{s}", ha="center", va="center", color="white", fontsize=8)
    ax.set_title("ECPR gate status (stopped before full CV)")
    save(fig, "F8_gates.png")


def pair_fig():
    fig, ax = plt.subplots(figsize=(6.2, 3.4)); ax.axis("off")
    ax.add_patch(plt.Rectangle((0.05, 0.1), 0.35, 0.8, facecolor="#e2e8f0", edgecolor="#334155"))
    ax.text(0.225, 0.5, "ASI image\n440x440", ha="center", va="center")
    pts = np.array([[0.25, 0.32], [0.35, 0.45], [0.45, 0.55], [0.55, 0.62], [0.62, 0.72],
                    [0.30, 0.68], [0.48, 0.30], [0.58, 0.42], [0.40, 0.75], [0.66, 0.35]])
    xy = np.c_[0.05 + pts[:, 0] * 0.35, 0.1 + pts[:, 1] * 0.8]
    ax.scatter(xy[:, 0], xy[:, 1], s=40, c="#2563eb")
    for i in range(1, len(xy)):
        ax.plot([xy[0, 0], xy[i, 0]], [xy[0, 1], xy[i, 1]], color="#94a3b8", lw=1)
    for i, j in [(1, 2), (3, 4), (5, 6), (7, 8)]:
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color="#dc2626", lw=1.2)
    ax.text(0.55, 0.05, "blue: top-10 candidates; red: hard / separated extra edges", fontsize=8)
    ax.set_title("sparse comparison graph per image (18 edges)")
    save(fig, "F2_pair_graph.png")


def full_fig():
    F = pd.read_csv(ROOT / "results/phase11/summary.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.bar(F.method, F["recall@5_iou0.5"], color=["#111827", "#22c55e", "#f59e0b", "#3b82f6"][:len(F)])
    ax.set_ylim(0, 0.65); ax.set_ylabel("R@5 @ IoU>=0.5")
    ax.set_title("forced full 354-image five-fold")
    save(fig, "F9_full_cv.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arch(); pair_fig(); mode_fig(); order_fig(); graph_fig(); unc_fig(); cost_fig(); gate_fig(); full_fig()
    print("FIGURES_OK")


if __name__ == "__main__":
    main()
