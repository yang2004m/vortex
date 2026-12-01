"""Phase 6a — quantitative evaluation of E1 (whole image) and E2 (GT crop).

For every (text strategy, aggregation, scoring mode) configuration:
  * threshold is chosen on the VALIDATION split (Youden-J on the ROC curve),
  * ROC-AUC / PR-AUC / balanced accuracy / F1 / sensitivity / specificity are
    reported on the independent TEST split at that validation threshold.

Outputs
    results/E1_full_image/metrics.csv      E1 binary metrics (val + test)
    results/E1_full_image/distribution.csv per-image scores (test)
    results/E2_target_crop/metrics.csv     E2 region-level binary metrics
    results/E2_target_crop/paired_tests.csv paired comparison full vs crop
    reports/table2_whole_image.md, table3_target_crop.md

Usage: python src/evaluate_classification.py
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import bootstrap_ci, load_config, save_csv, setup_logging


def auc_ci(y, s, iters=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    n = len(y)
    for _ in range(iters):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def choose_threshold(y_val, s_val) -> float:
    fpr, tpr, thr = roc_curve(y_val, s_val)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def metrics_at(y, s, thr) -> dict:
    pred = (np.asarray(s) >= thr).astype(int)
    y = np.asarray(y)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": thr,
        "roc_auc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "precision": float(tp / (tp + fp)) if (tp + fp) else float("nan"),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "n": int(len(y)),
    }


def evaluate_long(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    rows = []
    for (st, agg, kind), grp in df.groupby(["strategy", "aggregation", "score_kind"]):
        val = grp[grp["split"] == "val"]
        test = grp[grp["split"] == "test"]
        if val.empty or test.empty or val["label"].nunique() < 2:
            continue
        thr = choose_threshold(val["label"].to_numpy(), val["score"].to_numpy())
        m_val = metrics_at(val["label"], val["score"], thr)
        m_test = metrics_at(test["label"], test["score"], thr)
        lo, hi = auc_ci(test["label"].to_numpy(), test["score"].to_numpy(),
                        seed=int(zlib.crc32(f"{tag}|{st}|{agg}|{kind}".encode())) % 10000, iters=1000)
        rows.append({
            "experiment": tag, "strategy": st, "aggregation": agg, "score_kind": kind,
            "n_val": m_val["n"], "n_test": m_test["n"],
            "threshold_val": round(thr, 5),
            "test_roc_auc": round(m_test["roc_auc"], 4),
            "test_roc_auc_ci95_low": round(lo, 4), "test_roc_auc_ci95_high": round(hi, 4),
            "test_pr_auc": round(m_test["pr_auc"], 4),
            "test_balanced_accuracy": round(m_test["balanced_accuracy"], 4),
            "test_f1": round(m_test["f1"], 4),
            "test_sensitivity": round(m_test["sensitivity"], 4),
            "test_specificity": round(m_test["specificity"], 4),
            "test_precision": round(m_test["precision"], 4),
            "val_roc_auc": round(m_val["roc_auc"], 4),
            "val_f1": round(m_val["f1"], 4),
            "test_tp": m_test["tp"], "test_fp": m_test["fp"],
            "test_tn": m_test["tn"], "test_fn": m_test["fn"],
        })
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, cols, headers=None) -> str:
    headers = headers or cols
    L = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        L.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["project"]["root"])
    log = setup_logging("evaluate_classification", str(root / "reports"))
    res = Path(cfg["paths"]["res_root"])
    e1 = res / "E1_full_image"
    e2 = res / "E2_target_crop"

    # ------------------------------------------------------------- E1
    d = pd.read_csv(e1 / "scores_long.csv")
    m1 = evaluate_long(d, "E1_whole_image")
    save_csv(e1 / "metrics.csv", m1.to_dict("records"))
    d[d["split"] == "test"].to_csv(e1 / "distribution_test.csv", index=False, encoding="utf-8-sig")
    log.info("E1 metrics rows: %d", len(m1))

    # ------------------------------------------------------------- E2
    crop = pd.read_csv(e2 / "target_crop_similarity.csv")
    split_map = pd.concat([pd.read_csv(root / f"data/splits/{s}.csv").assign(split=s) for s in ["val", "test"]])
    split_map = dict(zip(split_map["image_id"], split_map["split"]))
    crop["split"] = crop["item_id"].map(split_map).fillna("test")
    neg_regions = crop[crop["crop_kind"] == "negative_region"]
    m2_parts = []
    for f in cfg["crops"]["expansion_factors"]:
        pos_f = crop[(crop["crop_kind"] == "gt_target") & (np.isclose(crop["factor"], f))]
        sub = pd.concat([pos_f, neg_regions], ignore_index=True)
        part = evaluate_long(sub, f"E2_target_crop_f{f}")
        part["crop_factor"] = f
        m2_parts.append(part)
    m2 = pd.concat(m2_parts, ignore_index=True) if m2_parts else pd.DataFrame()
    save_csv(e2 / "metrics.csv", m2.to_dict("records"))
    log.info("E2 metrics rows: %d", len(m2))

    # ------------------------------------------------------------- E2 paired test
    # full image vs target crop, primary configuration T3_balanced / max / contrastive
    cmp = pd.read_csv(e2 / "target_vs_full_comparison.csv")
    cmp["split"] = cmp["image_id"].map(split_map).fillna("test")
    factors = cfg["crops"]["expansion_factors"]
    paired = []
    for st in ["T0", "T1", "T2", "T3", "T3_balanced"]:
        if f"full_{st}" not in cmp:
            continue
        for f in factors:
            c = f"crop{f}_{st}"
            if c not in cmp:
                continue
            sub = cmp.dropna(subset=[f"full_{st}", c])
            for split in ["val", "test", "all"]:
                s = sub if split == "all" else sub[sub["split"] == split]
                if len(s) < 5:
                    continue
                diff = s[c].to_numpy() - s[f"full_{st}"].to_numpy()
                w = sps.wilcoxon(diff) if np.any(diff != 0) else None
                t = sps.ttest_rel(s[c], s[f"full_{st}"])
                mean, lo, hi = bootstrap_ci(diff, iters=2000, ci=0.95,
                                            seed=cfg["project"]["seed"] % 2**31)
                paired.append({
                    "text_strategy": st, "crop_factor": f, "split": split, "n_images": len(s),
                    "mean_full": round(float(s[f"full_{st}"].mean()), 4),
                    "mean_crop": round(float(s[c].mean()), 4),
                    "mean_delta": round(float(diff.mean()), 4),
                    "delta_ci95_low": round(lo, 4), "delta_ci95_high": round(hi, 4),
                    "wilcoxon_p": round(float(w.pvalue), 6) if w is not None else 1.0,
                    "paired_t_p": round(float(t.pvalue), 6),
                })
    paired_df = pd.DataFrame(paired)
    save_csv(e2 / "paired_tests.csv", paired_df.to_dict("records"))
    log.info("E2 paired rows: %d", len(paired_df))

    # ------------------------------------------------------------- markdown tables
    sel1 = m1[m1["score_kind"] == "contrastive"].sort_values(["strategy", "aggregation"])
    t2 = ["# Table 2 — Whole-Image Similarity Results (E1)\n",
          "Threshold chosen on the validation split (Youden-J), metrics reported on the independent test split.",
          "Scores are `D = S_V - S_N` (contrastive) aggregated by max / top-3-mean / prototype.\n"]
    t2.append(md_table(sel1, ["strategy", "aggregation", "n_test", "test_roc_auc",
                              "test_roc_auc_ci95_low", "test_roc_auc_ci95_high", "test_pr_auc",
                              "test_balanced_accuracy", "test_f1", "test_sensitivity",
                              "test_specificity", "threshold_val"],
                       ["Text strategy", "Agg", "n_test", "ROC-AUC", "CI low", "CI high", "PR-AUC",
                        "Bal. acc", "F1", "Sens", "Spec", "Thr(val)"]))
    pos_only = m1[m1["score_kind"] == "positive_only"].sort_values(["strategy", "aggregation"])
    if not pos_only.empty:
        t2.append("\nPositive-only scores (no negative text bank; AUC of S_V alone):\n")
        t2.append(md_table(pos_only, ["strategy", "aggregation", "test_roc_auc", "test_roc_auc_ci95_low",
                                      "test_roc_auc_ci95_high", "test_balanced_accuracy", "test_f1"],
                           ["Text strategy", "Agg", "ROC-AUC", "CI low", "CI high", "Bal. acc", "F1"]))
    (root / "reports/table2_whole_image.md").write_text("\n".join(t2) + "\n", encoding="utf-8")

    sel2 = m2[(m2["score_kind"] == "contrastive") & (m2["aggregation"] == "max")
              & (np.isclose(m2["crop_factor"].astype(float), 1.0))].sort_values("strategy")
    t3 = ["# Table 3 — Target Crop Matching Results (E2)\n",
          "Region level: GT-box crops vs size-matched random crops of non-vortex images.",
          "Threshold chosen on the validation split (Youden-J); metrics on the independent test split.",
          "Expansion factor 1.0 (exact human box), contrastive score `D`, max aggregation:\n"]
    t3.append(md_table(sel2, ["strategy", "n_test", "test_roc_auc", "test_roc_auc_ci95_low",
                              "test_roc_auc_ci95_high", "test_pr_auc", "test_balanced_accuracy",
                              "test_f1", "test_sensitivity", "test_specificity"],
                       ["Text strategy", "n_test", "ROC-AUC", "CI low", "CI high", "PR-AUC",
                        "Bal. acc", "F1", "Sens", "Spec"]))
    tref = m2[(m2["score_kind"] == "contrastive") & (m2["aggregation"] == "max")
              & (m2["strategy"].isin(["T0", "T1_balanced", "T3", "T3_balanced"]))]
    if not tref.empty:
        t3.append("\nEffect of the box expansion factor (contrastive score, max aggregation):\n")
        t3.append(md_table(tref.sort_values(["strategy", "crop_factor"]),
                           ["strategy", "crop_factor", "n_test", "test_roc_auc", "test_roc_auc_ci95_low",
                            "test_roc_auc_ci95_high", "test_balanced_accuracy", "test_f1"],
                           ["Strategy", "Factor", "n_test", "ROC-AUC", "CI low", "CI high",
                            "Bal. acc", "F1"]))
    body = paired_df[paired_df["split"] == "test"].sort_values(["text_strategy", "crop_factor"])
    if not body.empty:
        t3.append("\nPaired comparison on the test split, `D(crop) - D(full)` per vortex image "
                  "(bootstrap 95% CI over images, Wilcoxon signed-rank p):\n")
        t3.append(md_table(body, ["text_strategy", "crop_factor", "n_images", "mean_full", "mean_crop",
                                  "mean_delta", "delta_ci95_low", "delta_ci95_high", "wilcoxon_p"],
                           ["Strategy", "Factor", "n", "mean D(full)", "mean D(crop)", "mean Δ",
                            "Δ CI low", "Δ CI high", "p (Wilcoxon)"]))
    (root / "reports/table3_target_crop.md").write_text("\n".join(t3) + "\n", encoding="utf-8")
    log.info("tables written")
    print("EVALUATE_CLASSIFICATION_OK")


if __name__ == "__main__":
    main()

