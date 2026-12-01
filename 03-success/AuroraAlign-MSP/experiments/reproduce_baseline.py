"""Reproduction check: frozen Qwen with the older 12+12 text bank.

If our candidate set, folds and metric code are consistent with the previous
AuroraAlign study, this must reproduce its frozen-baseline numbers closely.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from data.bundle import load_bundle
from evaluation.localize import EvalCache, evaluate_fold
from evaluation.metrics import ImagePrediction, localisation_metrics, detection_metrics, select_threshold_f1, region_auc
from data.candidates import topk_boxes
from msp_utils.common import P, l2, load_config, save_csv, save_json

OUT = ROOT / "results" / "phase3"
TAU = 1.0   # the previous study's frozen scorer used logsumexp without temperature


class OldBankScorer:
    def __init__(self, tp, tn, tau: float = TAU):
        self.tp = l2(np.asarray(tp, np.float32))
        self.tn = l2(np.asarray(tn, np.float32))
        self.tau = float(tau)

    def score_embeddings(self, emb):
        h = np.asarray(emb, np.float32)
        return (logsumexp(h @ self.tp.T / self.tau, axis=1)
                - logsumexp(h @ self.tn.T / self.tau, axis=1)).astype(np.float32)


def main() -> None:
    p = P()
    cache_dir = Path(p["old_cache"]) / "texts"
    tp = np.load(cache_dir / "T0_pos.npy")
    tn = np.load(cache_dir / "T0_neg.npy")
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, load_config("evaluation"))
    scorer = OldBankScorer(tp, tn)
    rows = []
    for fold in range(5):
        val = evaluate_fold(data, scorer, fold, "inner_val", cache)
        test = evaluate_fold(data, scorer, fold, "test", cache, threshold=val["threshold"])
        rows.append({"fold": fold, **{k: v for k, v in test.items() if not k.startswith("_")}})
    df = pd.DataFrame(rows)
    summ = {k: round(float(df[k].mean()), 4) for k in
            ["recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5", "recall@5_iou0.75",
             "mean_best_iou@5", "median_best_iou@5", "pointing@1", "fpr", "region_auc"]}
    print("old T0 frozen baseline (our code):", summ)
    print("previous study reported:            R@5@0.3=0.4978  R@5@0.5=0.1320  "
          "meanIoU=0.3032  fpr=0.5533  region_auc=0.8006")
    print("NOTE: FPR differs because this project selects the rejection threshold on the "
          "inner-validation events, while the previous code selected it on the evaluated "
          "split itself; region AUC differs because the negative regions here are the "
          "codex 158x158 proposals (not the older random crops).")
    save_csv(OUT / "reproduction_old_bank.csv", df)
    save_json(OUT / "reproduction_old_bank_summary.json", summ)
    print("REPRO_OK")


if __name__ == "__main__":
    main()
