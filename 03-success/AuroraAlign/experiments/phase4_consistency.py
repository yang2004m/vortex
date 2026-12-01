"""Phase 4 — Cross-Scale Localization Consistency (CSLC).

Four consistency weights (0 / 0.25 / 0.5 / 1.0) on top of dual adapter +
hard negatives.  Views are the pre-encoded morphology-preserving augmentations
(horizontal flip, ±90° rotation, gamma) of the same region; the consistency term
is a squared difference between the two-view class distributions.

Outputs
    results/phase4/runs.csv, consistency_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from _sweep import run_sweep  # noqa: E402
from align_pipeline import DataHub  # noqa: E402
from core import all_cfg, logger, paths, save_csv  # noqa: E402
from specs import phase4_specs  # noqa: E402


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma separated config names")
    args = ap.parse_args()
    cfg = all_cfg()
    log = logger("phase4", paths(cfg)["reports"])
    hub = DataHub(cfg)
    df = run_sweep("phase4", phase4_specs(), seeds=(0, 1, 2), hub=hub)
    cols = ["test_recall@5_iou0.3", "test_recall@5_iou0.5", "test_mean_best_iou@5",
            "test_pointing@1", "test_fpr", "test_region_auc"]
    summ = df.groupby("config")[cols].agg(["mean", "std"]).reset_index()
    summ.columns = ["config"] + [f"{a}_{b}" for a, b in summ.columns[1:]]
    save_csv(ROOT / "results/phase4/consistency_summary.csv", summ.to_dict("records"))
    log.info("phase4 done")
    print("PHASE4_OK")


if __name__ == "__main__":
    main()

