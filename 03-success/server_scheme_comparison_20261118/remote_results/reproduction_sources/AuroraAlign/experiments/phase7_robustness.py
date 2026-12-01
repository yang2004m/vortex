"""Phase 7 — position / brightness / structure robustness analysis.

Uses the saved per-image predictions of the full system (A6) and of the frozen
baseline, plus the image attributes, to answer: does AuroraAlign still rely on
the centre prior, brightness or structure density?

Strata are defined on the **training** images first (median split), then applied
unchanged to the test folds.

Outputs
    results/phase7/strata_metrics.csv, prior_comparison.csv, score_correlations.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from align_pipeline import AlignSpec, DataHub  # noqa: E402
from core import all_cfg, logger, paths, save_csv  # noqa: E402
from evaluation.localization_metrics import ImagePrediction, iou  # noqa: E402
from localization.candidate_scoring import image_scores, make_scorer  # noqa: E402

FILEMAP = {
    "aurora_A6": ("phase8", "A6"),
    "frozen_A1": ("phase1", "P1_frozen_T0"),
    "dual_A3": ("phase2", "P2_dual"),
    "visual_classifier": ("phase2", "P2_visual"),
    "center_prior": (None, None),
    "brightness_prior": (None, None),
}


def load_preds(phase: str, config: str) -> pd.DataFrame:
    p = ROOT / "results" / phase / "predictions"
    files = sorted(p.glob(f"{config}_f*_s*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df


def per_image_metrics(preds: pd.DataFrame, gt: dict) -> pd.DataFrame:
    rows = []
    for (fold, image_id), g in preds.groupby(["fold", "image_id"]):
        top = g.nsmallest(5, "rank")
        if image_id not in gt:
            rows.append({"fold": fold, "image_id": image_id, "is_pos": 0,
                         "image_score": float(top["score"].max()), "best_iou": np.nan})
            continue
        boxes = top[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        ious = [iou(b, gt[image_id][0]) for b in boxes]
        rows.append({"fold": fold, "image_id": image_id, "is_pos": 1,
                     "image_score": float(top["score"].max()),
                     "best_iou": float(max(ious)),
                     "r5_03": float(max(ious) >= 0.3), "r5_05": float(max(ious) >= 0.5)})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = all_cfg()
    log = logger("phase7", paths(cfg)["reports"])
    hub = DataHub(cfg)
    out = ROOT / "results/phase7"

    ann = pd.read_csv(paths(cfg)["base_annotations"] / "annotated_images.csv")
    box = pd.read_csv(Path(cfg["data"]["project"]["upstream_v1_project"]) / "data/annotations/box_audit.csv")
    attr = box.set_index("image_id")[["center_offset_frac", "area_frac"]].rename(columns={"area_frac": "box_area_frac"})
    # image-level background brightness = mean window brightness of that image
    attr["gray_mean"] = hub.table.idx.groupby("image_id")["brightness"].mean()
    win = hub.table.idx.groupby("image_id")["brightness"].mean().rename("win_brightness")
    attr = attr.join(win, how="left")

    # strata thresholds fixed on TRAIN images only
    train_ids = ann[ann["date_group"].astype(str).isin(
        set(hub.inner[hub.inner.inner_role == "train"]["date_group"].astype(str)))]["image_id"]
    tr_attr = attr.loc[attr.index.intersection(train_ids)]
    radial_thr = float(tr_attr["center_offset_frac"].median())
    bright_thr = float(tr_attr["gray_mean"].median())
    log.info("strata thresholds (train only): radial=%.3f brightness=%.1f", radial_thr, bright_thr)

    rows, corr_rows = [], []
    for name, (phase, config) in FILEMAP.items():
        if phase is None:
            preds = None
        else:
            preds = load_preds(phase, config)
        if preds is None or preds.empty:
            # priors computed directly on the candidate table
            if name == "center_prior":
                s = -np.hypot((hub.table.idx["xmin"] + hub.table.idx["xmax"]) / 2 - 220,
                              (hub.table.idx["ymin"] + hub.table.idx["ymax"]) / 2 - 220).to_numpy(float)
            elif name == "brightness_prior":
                s = hub.table.idx["brightness"].to_numpy(float)
            else:
                continue
            rows_df = []
            for fold in sorted(hub.folds["outer_fold"].unique()):
                imgs = set(hub.folds[hub.folds.outer_fold == fold]["image_id"])
                sub = hub.table.subset_images(imgs)
                sc = s[sub.idx["row"].to_numpy()]
                for image_id in imgs:
                    r = sub.rows(image_id)
                    if len(r) == 0:
                        continue
                    order = np.argsort(-sc[r])[:5]
                    boxes = sub.idx.iloc[r][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)[order]
                    rows_df.append({"fold": fold, "image_id": image_id,
                                    "is_pos": int(image_id in hub.gt),
                                    "image_score": float(sc[r][order[0]]),
                                    "best_iou": float(max([iou(b, hub.gt[image_id][0]) for b in boxes]))
                                    if image_id in hub.gt else np.nan})
            per = pd.DataFrame(rows_df)
        else:
            per = per_image_metrics(preds, hub.gt)
        per["radial"] = per["image_id"].map(attr["center_offset_frac"])
        per["brightness"] = per["image_id"].map(attr["gray_mean"])
        per["box_area"] = per["image_id"].map(attr["box_area_frac"])
        for key, col, thr in [("radial", "radial", radial_thr), ("brightness", "brightness", bright_thr)]:
            per[f"{key}_stratum"] = np.where(per[col] <= thr, "low", "high")
            for strat, g in per.groupby(f"{key}_stratum"):
                pos = g[g.is_pos == 1]
                if len(pos) == 0:
                    continue
                rows.append({"method": name, "stratum_type": key, "stratum": strat,
                             "n_images": len(g), "n_pos": len(pos),
                             "recall@5_iou0.3": round(float((pos["best_iou"] >= 0.3).mean()), 4),
                             "recall@5_iou0.5": round(float((pos["best_iou"] >= 0.5).mean()), 4),
                             "mean_best_iou": round(float(pos["best_iou"].mean()), 4),
                             "mean_image_score_pos": round(float(pos["image_score"].mean()), 4),
                             "mean_image_score_neg": round(float(g[g.is_pos == 0]["image_score"].mean()), 4)
                             if (g.is_pos == 0).any() else np.nan})
        for col in ["radial", "brightness", "box_area"]:
            v = per[["image_score", col]].dropna()
            if len(v) > 5:
                corr_rows.append({"method": name, "attribute": col,
                                  "spearman_with_image_score": round(float(v.corr(method="spearman").iloc[0, 1]), 4),
                                  "n_images": len(v)})
    save_csv(out / "strata_metrics.csv", rows)
    save_csv(out / "score_correlations.csv", corr_rows)
    # prior comparison table
    pri = pd.read_csv(out / "strata_metrics.csv")
    summ = (pri.groupby("method")[["recall@5_iou0.3", "recall@5_iou0.5", "mean_best_iou"]]
            .mean().reset_index())
    save_csv(out / "prior_comparison.csv", summ.to_dict("records"))
    log.info("phase7 done")
    print("PHASE7_OK")


if __name__ == "__main__":
    main()



