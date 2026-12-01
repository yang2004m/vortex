"""Phase 8 — complete ablation table A0–B5.

Most ablation rows already exist in the Phase 1/2/3/4/5 result files; this script
(i) trains the few missing configurations with the *same* protocol, and
(ii) composes every row into one table with a single provenance column so that
no number can be traced back to the wrong run.

Missing rows trained here: A0, A5, A6, B0, B1.
A7 (A6 + text-conditioned refinement) and B4/B5 come from Phase 5.

Outputs
    results/phase8/ablation_table.csv, ablation_sources.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from _sweep import run_sweep  # noqa: E402
from align_pipeline import AlignSpec, DataHub  # noqa: E402
from core import all_cfg, logger, paths, save_csv  # noqa: E402
from specs import ablation_specs  # noqa: E402

NEW_ROWS = ["A0", "A5", "A6", "B0", "B1"]

# ablation id -> (phase directory, config name in that phase)
SOURCES = {
    "A0": ("phase8", "A0"),
    "A1": ("phase1", "P1_frozen_T0"),
    "A2": ("phase2", "P2_image"),
    "A3": ("phase2", "P2_dual"),
    "A4": ("phase3", "P3_hard"),
    "A5": ("phase8", "A5"),
    "A6": ("phase8", "A6"),
    "B0": ("phase8", "B0"),
    "B1": ("phase8", "B1"),
    "B2": ("phase1", "P1_train_T1"),
    "B3": ("phase1", "P1_train_T3"),
    "B4": ("phase5", None),
    "B5": ("phase5", None),
}

COLS = ["test_recall@1_iou0.3", "test_recall@5_iou0.3", "test_recall@5_iou0.5",
        "test_recall@5_iou0.75", "test_mean_best_iou@5", "test_pointing@1",
        "test_fpr", "test_roc_auc", "test_pr_auc", "test_region_auc"]


def main() -> None:
    cfg = all_cfg()
    log = logger("phase8", paths(cfg)["reports"])
    hub = DataHub(cfg)
    specs = {s.name: s for s in ablation_specs()}
    df_new = run_sweep("phase8", [specs[k] for k in NEW_ROWS], seeds=(0, 1, 2), hub=hub)
    rows = []
    for aid, (phase, conf) in SOURCES.items():
        if aid in ("B4", "B5"):
            continue
        p = ROOT / "results" / phase / "runs.csv"
        if not p.exists():
            log.warning("missing %s", p)
            continue
        d = pd.read_csv(p)
        d = d[d.config == conf]
        if d.empty:
            continue
        rec = {"ablation": aid, "config": conf, "source": f"results/{phase}/runs.csv",
               "n_runs": len(d), "folds": int(d.fold.nunique()), "seeds": int(d.seed.nunique())}
        for c in COLS:
            if c in d.columns:
                rec[f"{c}_mean"] = round(float(d[c].mean()), 4)
                rec[f"{c}_std"] = round(float(d[c].std()), 4)
        rows.append(rec)
    # B4/B5 from Phase 5 (refinement variants)
    p5 = ROOT / "results/phase5/refinement_paired.csv"
    if p5.exists():
        r5 = pd.read_csv(p5)
        for aid, variant in [("B4", "visual_only"), ("B5", "visual_text")]:
            sub = r5[r5.variant == variant]
            if sub.empty:
                continue
            rec = {"ablation": aid, "config": f"TCBR_{variant}", "source": "results/phase5/refinement_paired.csv",
                   "n_runs": len(sub), "folds": int(sub.fold.nunique()), "seeds": int(sub.seed.nunique())}
            for stage in ("before", "after"):
                for c in ["mean_best_iou@5", "recall@5_iou0.5", "recall@5_iou0.75"]:
                    col = f"{c}_{stage}"
                    if col in sub.columns:
                        rec[f"test_{c}_{stage}_mean"] = round(float(sub[col].mean()), 4)
                        rec[f"test_{c}_{stage}_std"] = round(float(sub[col].std()), 4)
                        if stage == "after":   # main table shows the refined performance
                            rec[f"test_{c}_mean"] = round(float(sub[col].mean()), 4)
                            rec[f"test_{c}_std"] = round(float(sub[col].std()), 4)
            rec["note"] = "post-refinement (B4/B5 are refinement variants, FPR not applicable)"
            rec["test_fpr_mean"] = float("nan")
            rows.append(rec)
    tbl = pd.DataFrame(rows)
    save_csv(ROOT / "results/phase8/ablation_table.csv", tbl.to_dict("records"))
    save_csv(ROOT / "results/phase8/ablation_sources.csv",
             [{"ablation": r["ablation"], "source": r["source"]} for r in rows])
    log.info("\n%s", tbl.to_string(index=False))
    print("PHASE8_OK")


if __name__ == "__main__":
    main()
