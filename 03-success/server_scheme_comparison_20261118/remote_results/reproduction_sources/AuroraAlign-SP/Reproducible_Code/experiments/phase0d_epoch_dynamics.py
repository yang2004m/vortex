"""Phase 0d — when does the collapse happen? (per-epoch representation dynamics)

Trains the dual adapter on fold 0 (seeds 0 and 1) and logs, for every epoch:
    training loss, text-side relation matrix statistics, text effective rank,
    image-side effective rank, Fisher ratios, gradient norms, and (every 10
    epochs) the inner-validation localisation metric.

The point is to distinguish three hypotheses:
    H1  collapse happens in the first few epochs (a shortcut);
    H2  collapse is progressive (structure decays as the classifier sharpens);
    H3  collapse is a late effect / a consequence of over-fitting.

Outputs
    results/phase0/epoch_collapse_dynamics.csv
    figures/Paper_Figures/FigP0_CollapseDynamics.{png,pdf}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sp.common import AURORA, P, cfg, l2, logger, save_csv  # noqa: E402
from sp.trainer import TrainSpec, train  # noqa: E402

OUT = ROOT / "results" / "phase0"
FIG = ROOT / "figures" / "Paper_Figures"


def main() -> None:
    c = cfg()
    p = P(c)
    log = logger("phase0d_epoch_dynamics", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(AURORA / "src"))
    from align_pipeline import DataHub, evaluate_fold
    from core import all_cfg as aurora_cfg

    hub = DataHub(aurora_cfg())
    reg = hub.regions
    gt = reg[(reg.role == "positive") & (reg.factor == 1.0)]
    ng = reg[reg.role == "negative"]
    gt_z = l2(np.stack([hub.region_emb[r] for r in gt.region_id]))
    ng_z = l2(np.stack([hub.region_emb[r] for r in ng.region_id]))

    def make_eval(fold: int):
        def ev(model):
            tp, tn = hub.texts["T0"]
            import torch as _t
            dev = next(model.parameters()).device
            bundle = {"kind": "model", "model": model, "proto": None, "device": dev,
                      "codes": (_t.tensor(tp).to(dev), _t.tensor(tn).to(dev))}
            m = evaluate_fold(hub, bundle, fold, "inner_val")
            return {"r5_03": m.get("recall@5_iou0.3", np.nan),
                    "r5_05": m.get("recall@5_iou0.5", np.nan),
                    "fpr": m.get("fpr", np.nan)}
        return ev

    rows = []
    for seed in (0, 1):
        spec = TrainSpec(name=f"dyn_seed{seed}", adapter="dual", codes="T0", epochs=120, seed=seed)
        model, hist, info = train(hub, spec, 0, gt_z, ng_z, eval_fn=make_eval(0), log_every=5)
        for h in hist:
            rows.append({"seed": seed, **h})
        log.info("seed %d: final text eff rank %.3f, pos_pos cos %.3f, val R@5@0.3 %.3f",
                 seed, hist[-1]["text_cent_eff_rank"], hist[-1]["text_pos_pos_mean"],
                 hist[-1].get("val_r5_03", float("nan")))
    df = pd.DataFrame(rows)
    save_csv(OUT / "epoch_collapse_dynamics.csv", df.to_dict("records"))
    make_figure(df)
    print("PHASE0D_OK")


def make_figure(df: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))
    for seed, g in df.groupby("seed"):
        g = g.sort_values("epoch")
        axes[0].plot(g.epoch, g["text_cent_eff_rank"], label=f"text (seed {seed})", lw=1.6)
    axes[0].plot(df.groupby("epoch")["region_img_cent_eff_rank"].mean(),
                 label="image regions", lw=1.6, ls="--", color="k")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("effective rank (log)")
    axes[0].set_title("(a) representational rank collapses within a few epochs")
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)

    for col, lab, c in [("text_pos_pos_mean", "pos–pos cosine", "#4c72b0"),
                        ("text_pos_neg_mean", "pos–neg cosine", "#c44e52"),
                        ("text_class_fisher_ratio", "Fisher ratio (text)", "#55a868")]:
        g = df.groupby("epoch")[col].mean()
        ax = axes[1] if col != "text_class_fisher_ratio" else axes[2]
        ax.plot(g.index, g.values, label=lab, color=c, lw=1.6)
    axes[1].axhline(0.922, ls=":", color="k", lw=1.0, label="frozen centroid cos")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("cosine")
    axes[1].set_title("(b) intra-class similarity saturates at 1")
    axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("epoch"); axes[2].set_ylabel("Fisher ratio (log)")
    axes[2].set_title("(c) class separation explodes")
    axes[2].legend(fontsize=7); axes[2].grid(alpha=0.3)
    fig.suptitle("Figure P0 — Collapse dynamics of the dual adapter (fold 0)", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIG / "FigP0_CollapseDynamics.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "FigP0_CollapseDynamics.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
