"""Phase 4 — joint analysis of semantic structure and cross-modal performance.

Question: does keeping the text semantic structure help localisation at all?
We now have ~37 operating points (7 baselines + 30 TSRP configurations), which is
enough to *describe* the relationship but NOT to claim causation.  The script
therefore reports:

    * the per-configuration trade-off table (structure vs localisation vs alignment)
    * Spearman correlation across configurations, with a bootstrap CI
    * the same correlation computed **within each fold** (a within-fold rank
      correlation is much harder to explain away than a between-config one)
    * the λ ranking per fold: does more relation weight monotonically change
      structure / localisation?

Outputs
    results/phase4/joint_points.csv
    results/phase4/joint_correlations.csv
    results/phase4/within_fold_correlations.csv
    figures/Paper_Figures/Fig11_JointAnalysis.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sp.common import P, cfg, logger, save_csv  # noqa: E402

OUT = ROOT / "results" / "phase4"
FIG = ROOT / "figures" / "Paper_Figures"

STRUCT = ["final_text_eff_rank", "final_text_pos_pos"]
PERF = ["test_recall@5_iou0.3", "test_recall@5_iou0.5", "test_mean_best_iou@5",
        "test_fpr", "test_region_auc"]
PAIRS = [("final_text_eff_rank", "test_recall@5_iou0.5"),
         ("final_text_eff_rank", "test_mean_best_iou@5"),
         ("final_text_eff_rank", "test_fpr"),
         ("final_text_pos_pos", "test_recall@5_iou0.5"),
         ("final_text_fisher", "test_recall@5_iou0.5")]


def load(rel, **kw):
    p = ROOT / rel
    return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame()


def main() -> None:
    c = cfg(); p = P(c)
    log = logger("phase4_joint", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)

    pts = []
    p1 = load("results/phase1/runs.csv")
    if not p1.empty:
        for _, r in p1.iterrows():
            pts.append({"source": "phase1", "config": r.config, "variant": "baseline",
                        "lam": 0.0, "fold": r.fold, "seed": r.seed,
                        **{k: r.get(k, np.nan) for k in STRUCT + PERF}})
    p2 = load("results/phase2/sweep.csv")
    if not p2.empty:
        for _, r in p2.iterrows():
            pts.append({"source": "phase2", "config": r.config, "variant": r.variant,
                        "lam": r.lam, "fold": r.fold, "seed": r.seed,
                        "final_text_eff_rank": r.get("final_text_eff_rank", np.nan),
                        "final_text_pos_pos": r.get("final_text_pos_pos", np.nan),
                        "final_text_fisher": r.get("final_text_fisher", np.nan),
                        **{k: r.get(k, np.nan) for k in PERF}})
    df = pd.DataFrame(pts)
    save_csv(OUT / "joint_points.csv", df.to_dict("records"))

    # ---- correlations across configurations (fold-averaged) ----
    agg = df.groupby(["source", "config", "variant", "lam"])[STRUCT + PERF].mean().reset_index()
    rows = []
    for a, b in PAIRS:
        if a not in agg or b not in agg:
            continue
        v = agg[[a, b]].dropna()
        if len(v) < 5:
            continue
        rho = float(spearmanr(v[a], v[b]).correlation)
        rng = np.random.default_rng(0)
        bs = [spearmanr(*(v.iloc[i][[a, b]].to_numpy(float) for i in
                          (rng.choice(len(v), size=len(v), replace=True),))).correlation
              for _ in range(500)] if False else []
        # bootstrap over configurations
        bs = []
        for _ in range(500):
            idx = rng.choice(len(v), size=len(v), replace=True)
            sub = v.iloc[idx]
            r = spearmanr(sub[a], sub[b]).correlation
            if np.isfinite(r):
                bs.append(r)
        lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if bs else (np.nan, np.nan)
        rows.append({"x": a, "y": b, "spearman": round(rho, 3),
                     "ci_lo": round(lo, 3), "ci_hi": round(hi, 3), "n_configs": len(v)})
    corr = pd.DataFrame(rows)
    save_csv(OUT / "joint_correlations.csv", corr.to_dict("records"))

    # ---- within-fold correlations (structure vs localisation) ----
    wrows = []
    for fold, g in df.groupby("fold"):
        gg = g.groupby(["source", "config"])[STRUCT + PERF].mean().reset_index()
        for a, b in PAIRS:
            if a not in gg or b not in gg:
                continue
            v = gg[[a, b]].dropna()
            if len(v) < 6:
                continue
            r = spearmanr(v[a], v[b]).correlation
            wrows.append({"fold": int(fold), "x": a, "y": b,
                          "spearman": round(float(r), 3) if np.isfinite(r) else np.nan,
                          "n_points": len(v)})
    w = pd.DataFrame(wrows)
    save_csv(OUT / "within_fold_correlations.csv", w.to_dict("records"))

    log.info("across-config correlations:\n%s", corr.to_string(index=False) if len(corr) else "none")
    if len(w):
        s = w.groupby(["x", "y"])["spearman"].agg(["mean", "min", "max"]).round(3)
        log.info("within-fold correlations:\n%s", s.to_string())
    make_figure(agg, corr, w)
    print("PHASE4_OK")


def make_figure(agg, corr, w):
    if agg.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    color = {"baseline": "#4c72b0", "global": "#dd8452", "intra": "#55a868",
             "topk": "#c44e52", "ranking": "#8172b3", "combined": "#937860"}
    for v, g in agg.groupby("variant"):
        axes[0].scatter(g["final_text_eff_rank"], g["test_recall@5_iou0.5"], s=26,
                        color=color.get(v, "#999"), label=v, alpha=0.85)
    axes[0].set_xlabel("text effective rank (structure retained)")
    axes[0].set_ylabel("test Recall@5 (IoU 0.5)")
    axes[0].set_title("(a) structure vs localisation (37 operating points)")
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
    if len(w):
        sub = w[w.y == "test_recall@5_iou0.5"]
        piv = sub.pivot_table(index="fold", columns="x", values="spearman")
        piv.plot(kind="bar", ax=axes[1], width=0.8)
        axes[1].set_ylabel("Spearman ρ (within fold)")
        axes[1].set_title("(b) within-fold rank correlation")
        axes[1].tick_params(axis="x", rotation=0, labelsize=7)
        axes[1].legend(fontsize=6)
        axes[1].axhline(0, color="k", lw=0.8)
    fig.suptitle("Figure 11 — Joint analysis: does preserving structure help localisation?", fontsize=10)
    plt.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "Fig11_JointAnalysis.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "Fig11_JointAnalysis.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
