"""Phase 6 — Data-Efficiency Benchmark (DEB).

Within every outer-train fold we sample a fraction of **independent training
events** (date groups), never patches, and retrain the same configurations:

    frozen            ratio-independent reference
    visual            logistic classifier on frozen embeddings
    dual              dual adapter, scientific text
    aurora            dual + hard negatives + preservation + consistency

Validation and test images are identical across ratios, so the curves measure the
effect of annotation budget only.  Ratios that leave fewer than `min_events`
training events are skipped and reported.

Outputs
    results/phase6/runs.csv, data_efficiency_curve.csv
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
from specs import data_efficiency_specs  # noqa: E402


def main() -> None:
    cfg = all_cfg()
    log = logger("phase6", paths(cfg)["reports"])
    hub = DataHub(cfg)
    ratios = cfg["training"]["data_efficiency"]["ratios"]
    min_events = cfg["training"]["data_efficiency"]["min_events"]
    base_specs = {s.name: s for s in data_efficiency_specs()}
    # frozen is ratio independent -> run once
    df_frozen = run_sweep("phase6", [base_specs["DE_frozen"]], seeds=(0,), hub=hub, save_ckpt=False)
    df_frozen["ratio"] = 0.0
    trained = ["DE_visual", "DE_dual", "DE_aurora"]
    rows = [df_frozen]
    meta = []
    for fold in sorted(hub.folds["outer_fold"].unique()):
        tr_events, _ = hub.inner_masks(fold)
        # only events that actually carry regions in this fold
        r = hub.region_train(fold, AlignSpec(name="x", codes="T0"))
        events = sorted(set(r["date_group"].astype(str)))
        n = len(events)
        for ratio in ratios:
            k = max(min_events, int(round(ratio * n)))
            if k > n:
                meta.append({"fold": fold, "ratio": ratio, "n_events_total": n, "n_events_used": n,
                             "note": "ratio exceeds available events -> capped"})
                continue
            rng = np.random.default_rng(int(20261113 + fold * 100 + ratio * 1000))
            chosen = tuple(sorted(rng.choice(events, size=k, replace=False).tolist()))
            meta.append({"fold": fold, "ratio": ratio, "n_events_total": n, "n_events_used": k,
                         "note": "ok"})
            for name in trained:
                spec = base_specs[name]
                spec.event_subset = chosen
                spec.name = f"{name}_r{int(ratio*100)}"
                out = run_sweep("phase6", [spec], seeds=(0, 1), folds=[fold], hub=hub, save_ckpt=False)
                out["ratio"] = ratio
                out["n_events_used"] = k
                rows.append(out)
                log.info("%s fold=%d ratio=%.2f events=%d -> R@5@0.3=%.3f", name, fold, ratio, k,
                         out["test_recall@5_iou0.3"].mean())
    df = pd.concat(rows, ignore_index=True)
    save_csv(ROOT / "results/phase6/runs.csv", df.to_dict("records"))
    save_csv(ROOT / "results/phase6/event_budget.csv", meta)
    df["method"] = df["config"].str.replace(r"_r\d+", "", regex=True)
    curve = (df.groupby(["method", "ratio"])
             [["test_recall@5_iou0.3", "test_recall@5_iou0.5", "test_mean_best_iou@5", "test_fpr"]]
             .agg(["mean", "std", "size"]).reset_index())
    curve.columns = ["method", "ratio"] + [f"{a}_{b}" for a, b in curve.columns[2:]]
    save_csv(ROOT / "results/phase6/data_efficiency_curve.csv", curve.to_dict("records"))
    log.info("phase6 done")
    print("PHASE6_OK")


if __name__ == "__main__":
    main()
