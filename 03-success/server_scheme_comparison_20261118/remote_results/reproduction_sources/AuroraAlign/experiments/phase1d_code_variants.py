"""Phase 1d — does de-collapsing the text bank change anything?

Phase 1c showed:
  * frozen class centroids of T0 have cosine 0.922;
  * a trained text adapter maps the bank to cos = -0.9994 with within-class
    standard deviation 0.0005 — i.e. it collapses 12 descriptions into ONE code.

So the question is whether the *input* collapse is what limits the system.  This
script feeds physically de-collapsed code sets into the same pipeline:

    T0            original (centroid cos  +0.922)
    T0_resid      shared direction removed   (centroid cos  -0.978)
    T0_centered   per-class mean removed     (centroid cos  -0.074)
    T0_wdiff      rank-1 class-difference direction (centroid cos -1.000)
    T0_split      half residual + half difference direction

Both the frozen encoder and the trained dual adapter are evaluated, on the same
outer folds and candidates, so the effect of the code geometry alone is visible.

Outputs
    results/phase1d/runs.csv, code_geometry_effect.csv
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

CODES = ["T0", "T0_resid", "T0_centered", "T0_wdiff", "T0_split"]


def main() -> None:
    cfg = all_cfg()
    log = logger("phase1d", paths(cfg)["reports"])
    hub = DataHub(cfg)
    specs = [AlignSpec(name=f"P1d_frozen_{c}", adapter="frozen", codes=c) for c in CODES]
    specs += [AlignSpec(name=f"P1d_dual_{c}", adapter="dual", codes=c)
              for c in ["T0", "T0_resid", "T0_wdiff"]]
    df = run_sweep("phase1d", specs, seeds=(0, 1, 2), hub=hub)
    cols = ["test_recall@5_iou0.3", "test_recall@5_iou0.5", "test_mean_best_iou@5",
            "test_fpr", "test_region_auc"]
    summ = df.groupby("config")[cols].agg(["mean", "std"]).reset_index()
    summ.columns = ["config"] + [f"{a}_{b}" for a, b in summ.columns[1:]]
    save_csv(ROOT / "results/phase1d/code_geometry_effect.csv", summ.to_dict("records"))
    log.info("\n%s", summ.round(3).to_string(index=False))
    print("PHASE1D_OK")


if __name__ == "__main__":
    main()
