"""Phase 1 — Representation Preservation Baselines (B0–B6).

Every baseline uses the identical folds, candidates, region samples, optimiser and
epoch budget; only the adapted sides / code source change.

    B0  Frozen Qwen                    (no adapter)
    B1  Image-only + mean text prototype  (single averaged vector per class)
    B2  Text-only                      (image side frozen)
    B3  Dual adapter
    B4  Dual + pointwise preservation
    B5  Image-only + 12 scientific texts (logsumexp over the bank)
    B6  Image-only + learnable class prototypes (no natural language)

B1 and B5 differ in the *text aggregation* (mean prototype vs logsumexp over 12
independent descriptions), which is exactly the distinction the task book asks to
make explicit; if they perform identically the report says so and recommends
merging them.

Outputs
    results/phase1/runs.csv, summary.csv, params.csv, per-fold predictions
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from sp.common import P, cfg, logger, save_csv  # noqa: E402
from sp.pipeline import SPData, Spec, eval_test, train_fold  # noqa: E402

OUT = ROOT / "results" / "phase1"

SPECS = {
    "B0_frozen": Spec(name="B0_frozen", adapter="frozen", codes="T0"),
    "B1_image_mean": Spec(name="B1_image_mean", adapter="image", codes="mean:T0"),
    "B2_text_only": Spec(name="B2_text_only", adapter="text", codes="T0"),
    "B3_dual": Spec(name="B3_dual", adapter="dual", codes="T0"),
    "B4_dual_pres": Spec(name="B4_dual_pres", adapter="dual", codes="T0", lam_pres=0.1),
    "B5_image_12texts": Spec(name="B5_image_12texts", adapter="image", codes="T0"),
    "B6_image_learnable": Spec(name="B6_image_learnable", adapter="image", codes="learnable"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--folds", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    c = cfg()
    p = P(c)
    log = logger("phase1_baselines", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"
    data = SPData()
    folds = [int(f) for f in args.folds.split(",")] if args.folds else data.folds
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    names = [args.only] if args.only else list(SPECS)

    runs_csv = OUT / "runs.csv"
    rows, done = [], set()
    if runs_csv.exists():
        prev = pd.read_csv(runs_csv)
        rows = prev.to_dict("records")
        done = {(r["config"], int(r["fold"]), int(r["seed"])) for _, r in prev.iterrows()}
        log.info("resume: %d rows", len(rows))

    for name in names:
        for fold in folds:
            for seed in seeds:
                if (name, fold, seed) in done:
                    continue
                spec = copy.deepcopy(SPECS[name])
                spec.seed = seed
                t0 = time.perf_counter()
                model, bank, tp, tn, hist = train_fold(data, spec, fold, dev)
                test = eval_test(data, model, bank, tp, tn, fold, dev)
                inner = eval_inner_metrics(data, model, bank, tp, tn, fold, dev)
                dt = time.perf_counter() - t0
                pr = model.n_params()
                diag = ({k: hist[-1][k] for k in ("text_eff_rank", "text_pos_pos_mean", "text_fisher")}
                        if hist else _frozen_diag(tp, tn))
                row = {"config": name, "fold": fold, "seed": seed, "adapter": spec.adapter,
                       "codes": spec.codes, "lam_pres": spec.lam_pres,
                       "params_total": pr["total"] + (bank.n_params() if bank is not None else 0),
                       "params_image": pr["image_adapter"], "params_text": pr["text_adapter"],
                       "epochs_run": len(hist), "seconds": round(dt, 1),
                       **{f"test_{k}": v for k, v in test.items()},
                       **{f"inner_{k}": v for k, v in inner.items()},
                       "final_text_eff_rank": diag["text_eff_rank"],
                       "final_text_pos_pos": diag["text_pos_pos_mean"],
                       "final_text_fisher": diag["text_fisher"]}
                rows.append(row)
                save_csv(runs_csv, rows)
                log.info("%s f%d s%d: R@5@0.3=%.3f R@5@0.5=%.3f IoU=%.3f FPR=%.3f rank=%.2f (%.0fs)",
                         name, fold, seed, test.get("recall@5_iou0.3", np.nan),
                         test.get("recall@5_iou0.5", np.nan), test.get("mean_best_iou@5", np.nan),
                         test.get("fpr", np.nan), row["final_text_eff_rank"], dt)
    df = pd.DataFrame(rows)
    cols = ["test_recall@5_iou0.3", "test_recall@5_iou0.5", "test_mean_best_iou@5",
            "test_pointing@1", "test_fpr", "test_region_auc", "test_region_pr_auc",
            "final_text_eff_rank", "final_text_pos_pos"]
    summ = df.groupby("config")[cols].agg(["mean", "std"]).reset_index()
    summ.columns = ["config"] + [f"{a}_{b}" for a, b in summ.columns[1:]]
    save_csv(OUT / "summary.csv", summ.to_dict("records"))
    log.info("\n%s", summ.round(3).to_string(index=False))
    print("PHASE1_OK")


def _frozen_diag(tp, tn):
    from sp.pipeline import _text_diag
    d = _text_diag(tp.cpu().numpy(), tn.cpu().numpy())
    return {"text_eff_rank": d["eff_rank"], "text_pos_pos_mean": d["pos_pos_mean"],
            "text_fisher": d["fisher"]}


def eval_inner_metrics(data, model, bank, tp, tn, fold, dev):
    from sp.pipeline import eval_inner

    return eval_inner(data, model, bank, tp, tn, fold, dev)


def eval_inner(data, model, bank, tp, tn, fold, dev):
    from sp.pipeline import eval_inner as _e

    return _e(data, model, bank, tp, tn, fold, dev)


if __name__ == "__main__":
    main()
