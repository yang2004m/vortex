"""Phase 3 — Cross-Modal Hard Negative Discrimination (CHND) and rejection.

Compares four negative-sampling regimes under identical training budgets:
    none / random / hard / mixed
and reports region-level discrimination plus image-level rejection
(FPR, TPR, precision, F1, ROC-AUC, PR-AUC, FPR@TPR90).

Hard negatives are mined **only** inside the outer-train folds, from reliable
non-vortex whole images (see src/mining/hard_negatives.py).

Outputs
    results/phase3/runs.csv, mining_audit.csv, rejection_summary.csv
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
from align_pipeline import DataHub  # noqa: E402
from core import all_cfg, logger, paths, save_csv  # noqa: E402
from specs import phase3_specs  # noqa: E402


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma separated config names")
    args = ap.parse_args()
    cfg = all_cfg()
    log = logger("phase3", paths(cfg)["reports"])
    hub = DataHub(cfg)
    specs = phase3_specs()
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        specs = [s for s in specs if s.name in keep]
    df = run_sweep("phase3", specs, seeds=(0, 1, 2), hub=hub)
    audit = (df.groupby(["config", "mining_mode"])
             .agg(n_runs=("fold", "size"), mean_mined=("n_mined", "mean")).reset_index())
    save_csv(ROOT / "results/phase3/mining_audit.csv", audit.to_dict("records"))
    cols = ["test_fpr", "test_recall_tpr", "test_precision", "test_f1", "test_roc_auc",
            "test_pr_auc", "test_fpr_at_tpr90", "test_recall@5_iou0.3", "test_region_auc"]
    summ = df.groupby("config")[cols].agg(["mean", "std"]).reset_index()
    summ.columns = ["config"] + [f"{a}_{b}" for a, b in summ.columns[1:]]
    save_csv(ROOT / "results/phase3/rejection_summary.csv", summ.to_dict("records"))
    log.info("phase3 done")
    print("PHASE3_OK")


if __name__ == "__main__":
    main()


