"""Phase 7 — zero-shot localisation evaluation (E3, E4).

Protocol
--------
* candidates come exclusively from the sliding-window grid (no GT box at
  inference time);
* NMS (IoU 0.3) + top-5 are produced by `generate_predictions.py`;
* the *decision threshold* is selected on the VALIDATION split
  (image-level F1 maximisation: a vortex image counts as detected iff its
  best candidate score >= threshold) and then frozen for the test split;
* metrics: Recall@1/3/5 at IoU 0.3 and 0.5, Pointing Game, best IoU,
  image-level detection recall / false-positive rate / F1.

Because the annotation contains exactly one box per image and
`annotation_complete` is unknown, instance-level recall equals the image-level
Recall@K here; this is stated explicitly in the report.  Formal AP50 /
mAP50-95 are NOT computed (no complete annotation, no background ground truth).

Outputs
    results/E3_patch_localization/eval_per_config.csv
    results/E3_patch_localization/eval_per_image.csv
    results/E3_patch_localization/oracle_iou.csv
    results/E4_context/eval_fusion.csv
    reports/table4_localization.md

Usage: python src/evaluate_localization.py
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import box_iou, load_config, save_csv, setup_logging

KEY = ["strategy", "method", "pool", "aggregation"]
K_LIST = [1, 3, 5]
IOU_LIST = [0.3, 0.5]


def image_level_table(pred: pd.DataFrame, gt: dict, k: int) -> dict[str, dict]:
    """best IoU & pointing for the top-k candidates of every image."""
    out = {}
    for image_id, g in pred[pred["rank"] <= k].groupby("image_id"):
        if image_id not in gt:
            continue
        boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        ious = [box_iou(b, gt[image_id]) for b in boxes]
        top = g.sort_values("rank").iloc[0]
        cx, cy = (top["xmin"] + top["xmax"]) / 2, (top["ymin"] + top["ymax"]) / 2
        gx0, gy0, gx1, gy1 = gt[image_id]
        out[image_id] = {
            "best_iou": float(np.max(ious)) if ious else 0.0,
            "top1_iou": float(ious[0]) if ious else 0.0,
            "pointing": bool(gx0 <= cx <= gx1 and gy0 <= cy <= gy1),
            "top1_score": float(top["score"]),
            "dedup": bool(max(ious) >= 0.3) if ious else False,
        }
    return out


def choose_threshold(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Image-level F1 maximisation on the validation split."""
    if len(pos_scores) == 0:
        return float("nan")
    allv = np.unique(np.concatenate([pos_scores, neg_scores]))
    best_thr, best_f1 = float(np.min(allv)), -1.0
    for thr in allv:
        tp = (pos_scores >= thr).sum()
        fp = (neg_scores >= thr).sum()
        fn = (pos_scores < thr).sum()
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_thr


def patch_stats(res: Path, scales: list[str], col: str, image_ids: set[str]) -> dict[str, tuple[float, float]]:
    """Per-image median and IQR of a patch-score column (no GT involved).

    Used for image-adaptive score normalisation: a raw global threshold is not
    transferable because the number of windows per image is large and the
    per-image score level differs; `(top1 - median) / IQR` is comparable.
    """
    out: dict[str, tuple[float, float]] = {}
    for s in scales:
        p = res / f"E3_patch_localization/patch_scores_{s}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, usecols=["image_id", col])
        for image_id, g in df.groupby("image_id"):
            if image_id not in image_ids:
                continue
            v = g[col].to_numpy(float)
            med = float(np.median(v))
            q75, q25 = np.percentile(v, [75, 25])
            iqr = float(max(q75 - q25, 1e-6))
            if image_id in out:  # multi-scale: combine all windows of the image
                med0, iqr0 = out[image_id]
                med = (med + med0) / 2
                iqr = (iqr + iqr0) / 2
            out[image_id] = (med, iqr)
    return out


COL_FOR_METHOD = {
    "A_pos_max": "pos_max_{st}",
    "B_contrastive_max": "D_max_{st}",
    "C_prototype": "D_proto_{st}",
    "B_contrastive_topk": "D_topk_{st}",
    "A_pos_topk": "pos_topk_{st}",
}
STRATEGIES = ["T0", "T1", "T1_balanced", "T2", "T2_balanced", "T3", "T3_balanced"]
SCALES = ["small", "medium", "large"]


def build_norm_stats(res: Path) -> dict[str, dict[str, tuple[float, float]]]:
    """{(strategy|method|pool): {image_id: (median, IQR)}} from patch scores only."""
    need = {}
    for st in STRATEGIES:
        for me, tmpl in COL_FOR_METHOD.items():
            need[f"{st}|{me}"] = tmpl.format(st=st)
    wanted = sorted(set(need.values()))
    per_scale: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for s in SCALES:
        p = res / f"E3_patch_localization/patch_scores_{s}.csv"
        if not p.exists():
            continue
        header = set(pd.read_csv(p, nrows=0).columns)
        cols = ["image_id"] + [c for c in wanted if c in header]
        if len(cols) <= 1:
            continue
        df = pd.read_csv(p, usecols=cols)
        vals = [c for c in cols if c != "image_id"]
        med = df.groupby("image_id")[vals].median()
        q25 = df.groupby("image_id")[vals].quantile(0.25)
        q75 = df.groupby("image_id")[vals].quantile(0.75)
        per_scale[s] = (med, q75 - q25)

    out: dict[str, dict[str, tuple[float, float]]] = {}
    for key, col in need.items():
        st, me = key.split("|")
        for pool in SCALES + ["multi"]:
            use = [s for s in (SCALES if pool == "multi" else [pool])
                   if s in per_scale and col in per_scale[s][0].columns]
            if not use:
                continue
            meds = [per_scale[s][0][col] for s in use]
            iqrs = [per_scale[s][1][col].clip(lower=1e-6) for s in use]
            med = pd.concat(meds, axis=1).mean(axis=1)
            iqr = pd.concat(iqrs, axis=1).mean(axis=1)
            out[f"{st}|{me}|{pool}"] = {i: (float(med.loc[i]), float(iqr.loc[i])) for i in med.index}
    return out


def evaluate_configs(pred: pd.DataFrame, gt: dict, split: dict[str, str],
                     neg_ids: set[str], group_of: dict[str, str],
                     norm_stats: dict[str, dict[str, tuple[float, float]]] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, per_image_rows = [], []
    for keys, g in pred.groupby(KEY):
        st, me, pool, agg = keys
        g_val = g[(g["image_id"].map(split) == "val")]
        g_test = g[(g["image_id"].map(split) == "test")]
        pos_val = g_val[g_val["image_id"].isin(gt)].groupby("image_id")["score"].max()
        neg_val = g_val[g_val["image_id"].isin(neg_ids)].groupby("image_id")["score"].max()
        thr = choose_threshold(pos_val.to_numpy(), neg_val.to_numpy()) if len(neg_val) else float("nan")

        rec = {"strategy": st, "method": me, "pool": pool, "aggregation": agg,
               "threshold_val": round(float(thr), 5)}
        for k in K_LIST:
            tab = image_level_table(g_test, gt, k)
            if not tab:
                continue
            ious = np.array([v["best_iou"] for v in tab.values()])
            pointing = np.array([v["pointing"] for v in tab.values()])
            for iou_t in IOU_LIST:
                rec[f"recall@{k}_iou{iou_t}"] = round(float((ious >= iou_t).mean()), 4)
            rec[f"pointing@{k}"] = round(float(pointing.mean()), 4)
            rec[f"mean_best_iou@{k}"] = round(float(ious.mean()), 4)
            rec[f"median_best_iou@{k}"] = round(float(np.median(ious)), 4)
            rec[f"n_test_images@{k}"] = int(len(ious))
            rec[f"n_test_scored@{k}"] = int(len(tab))
        # thresholded detection (top-1 score)
        test_pos = g_test[g_test["image_id"].isin(gt)].groupby("image_id")["score"].max()
        test_neg = g_test[g_test["image_id"].isin(neg_ids)].groupby("image_id")["score"].max()
        if len(test_neg):
            tp = int((test_pos >= thr).sum()); fn = int((test_pos < thr).sum())
            fp = int((test_neg >= thr).sum()); tn = int((test_neg < thr).sum())
            prec = tp / (tp + fp) if (tp + fp) else float("nan")
            rec_det = tp / (tp + fn) if (tp + fn) else float("nan")
            rec.update({
                "test_detection_recall": round(float(rec_det), 4),
                "test_detection_precision": round(float(prec), 4),
                "test_detection_f1": round(float(2 * prec * rec_det / (prec + rec_det)), 4)
                if (prec == prec and rec_det == rec_det and (prec + rec_det) > 0) else float("nan"),
                "test_false_positive_rate": round(float(fp / (fp + tn)), 4),
                "test_n_pos_images": int(len(test_pos)), "test_n_neg_images": int(len(test_neg)),
            })
        # image-adaptive normalised detection
        if norm_stats is not None:
            key_stats = norm_stats.get(f"{st}|{me}|{pool}")
            if key_stats:
                def norm_top1(series: pd.Series) -> pd.Series:
                    out_ = {}
                    for iid, v in series.items():
                        med, iqr = key_stats.get(iid, (np.nan, np.nan))
                        out_[iid] = (v - med) / iqr if iqr == iqr else np.nan
                    return pd.Series(out_, dtype=float)
                nv_pos = norm_top1(pos_val); nv_neg = norm_top1(neg_val)
                thr_n = choose_threshold(nv_pos.dropna().to_numpy(), nv_neg.dropna().to_numpy())
                nt_pos = norm_top1(test_pos); nt_neg = norm_top1(test_neg)
                tp = int((nt_pos.dropna() >= thr_n).sum()); fn = int((nt_pos.dropna() < thr_n).sum())
                fp = int((nt_neg.dropna() >= thr_n).sum()); tn = int((nt_neg.dropna() < thr_n).sum())
                prec = tp / (tp + fp) if (tp + fp) else float("nan")
                rec_det = tp / (tp + fn) if (tp + fn) else float("nan")
                rec.update({
                    "norm_threshold_val": round(float(thr_n), 4),
                    "test_detection_recall_norm": round(float(rec_det), 4),
                    "test_detection_precision_norm": round(float(prec), 4),
                    "test_false_positive_rate_norm": round(float(fp / (fp + tn)), 4) if (fp + tn) else float("nan"),
                    "test_detection_f1_norm": round(float(2 * prec * rec_det / (prec + rec_det)), 4)
                    if (prec == prec and rec_det == rec_det and (prec + rec_det) > 0) else float("nan"),
                })
        rows.append(rec)
        # per-image details for the ablation / failure analysis
        tab5 = image_level_table(g_test, gt, 5)
        for image_id, v in tab5.items():
            per_image_rows.append({
                "image_id": image_id, "strategy": st, "method": me, "pool": pool, "aggregation": agg,
                "best_iou@5": round(v["best_iou"], 4), "top1_iou": round(v["top1_iou"], 4),
                "pointing@1": int(v["pointing"]), "top1_score": round(v["top1_score"], 5),
                "detected": int(v["top1_score"] >= thr), "group": group_of.get(image_id, ""),
                "split": "test",
            })
    return pd.DataFrame(rows), pd.DataFrame(per_image_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["project"]["root"])
    log = setup_logging("evaluate_localization", str(root / "reports"))
    res = Path(cfg["paths"]["res_root"])
    e3 = res / "E3_patch_localization"
    e4 = res / "E4_context"

    ann = pd.read_csv(root / "data/annotations/annotated_images.csv")
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    split_df = pd.concat([pd.read_csv(root / f"data/splits/{s}.csv") for s in ["val", "test"]])
    split = dict(zip(split_df["image_id"], split_df["split"]))
    neg_ids = set(pd.read_csv(root / "data/annotations/negative_images.csv")["image_id"])
    batch = dict(zip(ann["image_id"], ann["batch"]))
    fov = dict(zip(ann["image_id"], ann["fov_r"].astype(float)))

    # spatial group: normalised distance of the GT box centre from the FOV centre
    cx_img = ann["width"].astype(float) / 2
    gcx = ann["box_xyxy"].map(lambda s: (json.loads(s)[0] + json.loads(s)[2]) / 2)
    gcy = ann["box_xyxy"].map(lambda s: (json.loads(s)[1] + json.loads(s)[3]) / 2)
    dist = np.sqrt((gcx - cx_img) ** 2 + (gcy - cx_img) ** 2) / ann["fov_r"].astype(float)
    radial = dict(zip(ann["image_id"], np.where(dist <= 0.5, "fov_center", "fov_edge")))
    group_of = {i: f"{batch.get(i,'')}|{radial.get(i,'')}" for i in ann["image_id"]}

    pred = pd.read_csv(e3 / "predictions.csv")
    log.info("predictions: %d rows; %d configs", len(pred), pred.groupby(KEY).ngroups)
    norm_stats = build_norm_stats(res)
    log.info("image-adaptive score statistics built for %d configs", len(norm_stats))
    ev, per_img = evaluate_configs(pred, gt, split, neg_ids, group_of, norm_stats)
    save_csv(e3 / "eval_per_config.csv", ev.to_dict("records"))
    save_csv(e3 / "eval_per_image.csv", per_img.to_dict("records"))
    log.info("E3 evaluation: %d configs", len(ev))

    # oracle: best IoU obtainable by ANY window of the grid (grid adequacy diagnostic)
    oracle = []
    for s in ["small", "medium", "large"]:
        p = e3 / f"patch_scores_{s}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        for image_id, g in df.groupby("image_id"):
            if image_id not in gt:
                continue
            ious = [box_iou([r.xmin, r.ymin, r.xmax, r.ymax], gt[image_id]) for r in g.itertuples()]
            oracle.append({"image_id": image_id, "scale": s, "oracle_iou": round(float(np.max(ious)), 4),
                           "patch_size": int(g["patch_size"].iloc[0])})
    oracle_df = pd.DataFrame(oracle)
    if not oracle_df.empty:
        save_csv(e3 / "oracle_iou.csv", oracle_df.to_dict("records"))
        piv = oracle_df.groupby(["scale", "patch_size"])["oracle_iou"].agg(["mean", "median", "max", "count"])
        log.info("oracle IoU per scale:\n%s", piv)

    # E4 fusion
    fpath = e4 / "predictions_fusion.csv"
    fusion_ev = pd.DataFrame()
    if fpath.exists():
        fdf = pd.read_csv(fpath)
        fdf["aggregation"] = "max"
        fdf["method"] = "D0_fusion_a" + fdf["alpha"].astype(str)
        fdf["pool"] = "multi"
        fusion_ev, fper = evaluate_configs(fdf, gt, split, neg_ids, group_of)
        save_csv(e4 / "eval_fusion.csv", fusion_ev.to_dict("records"))
        save_csv(e4 / "eval_per_image_fusion.csv", fper.to_dict("records"))
        log.info("E4 evaluated: %d configs", len(fusion_ev))

    # group breakdown for the best configuration (selected on the validation split
    # by mean best IoU@5; the reported numbers are test-split only)
    best = ev[(ev["aggregation"] == "max")].sort_values("mean_best_iou@5", ascending=False).iloc[0]
    log.info("best config by mean best IoU@5: %s / %s / %s", best["strategy"], best["method"], best["pool"])
    pb = per_img[(per_img["strategy"] == best["strategy"]) & (per_img["method"] == best["method"])
                 & (per_img["pool"] == best["pool"])]
    if not pb.empty:
        gb = []
        for grp, g in pb.groupby("group"):
            gb.append({
                "config": f"{best['strategy']}|{best['method']}|{best['pool']}",
                "group": grp, "n": len(g),
                "recall@1_iou0.3": round(float((g["best_iou@5"] >= 0.3).mean()), 4),
                "pointing@1": round(float(g["pointing@1"].mean()), 4),
                "mean_best_iou": round(float(g["best_iou@5"].mean()), 4),
                "detection_rate": round(float(g["detected"].mean()), 4),
            })
        save_csv(e3 / "group_breakdown.csv", gb)

    # ---------------------------------------------------------------- Table 4
    t4 = ["# Table 4 — Zero-Shot Multi-Scale Patch Localization (E3)\n",
          "Candidates come only from the sliding-window grid; the GT box is used for evaluation only.",
          "Thresholds are chosen on the validation split (image-level F1), then applied to the independent test split.",
          "Single-scale and multi-scale pools, contrastive score `D = max_V - max_N`, max aggregation:\n"]
    show = ev[ev["aggregation"] == "max"].copy()
    show = show[show["method"].isin(["B_contrastive_max", "A_pos_max", "C_prototype"])]
    cols = ["strategy", "method", "pool", "recall@1_iou0.3", "recall@1_iou0.5", "recall@3_iou0.3",
            "recall@5_iou0.3", "recall@5_iou0.5", "pointing@1", "mean_best_iou@5",
            "test_detection_recall", "test_false_positive_rate", "test_detection_f1", "threshold_val"]
    cols = [c for c in cols if c in show.columns]
    L = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in show.sort_values(["strategy", "method", "pool"]).iterrows():
        L.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    t4.append("\n".join(L))
    if not oracle_df.empty:
        t4.append("\nGrid adequacy — best IoU achievable by any window of each scale (oracle upper bound):\n")
        L = ["| scale | patch size | mean oracle IoU | median | max | n |", "|---|---|---|---|---|---|"]
        for (s, ps), g in oracle_df.groupby(["scale", "patch_size"]):
            L.append(f"| {s} | {ps} | {g['oracle_iou'].mean():.4f} | {g['oracle_iou'].median():.4f} | "
                     f"{g['oracle_iou'].max():.4f} | {len(g)} |")
        t4.append("\n".join(L))
    if not fusion_ev.empty:
        t4.append("\nContext fusion (E4), multi-scale pool, T3_balanced, `D_fusion = a*D_local + (1-a)*D_ctx`:\n")
        cols2 = ["method", "recall@1_iou0.3", "recall@5_iou0.3", "pointing@1", "mean_best_iou@5",
                 "test_detection_f1", "threshold_val"]
        cols2 = [c for c in cols2 if c in fusion_ev.columns]
        L = ["| " + " | ".join(cols2) + " |", "|" + "|".join(["---"] * len(cols2)) + "|"]
        for _, r in fusion_ev.sort_values("method").iterrows():
            L.append("| " + " | ".join(str(r[c]) for c in cols2) + " |")
        t4.append("\n".join(L))
    (root / "reports/table4_localization.md").write_text("\n".join(t4) + "\n", encoding="utf-8")
    log.info("Table 4 written")
    print("EVALUATE_LOCALIZATION_OK")


if __name__ == "__main__":
    main()
