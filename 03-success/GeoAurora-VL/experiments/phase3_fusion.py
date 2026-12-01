"""Phase 4 — Geometry-Semantic Candidate Re-ranking (GSCR) on FIXED proposals.

All compared methods score exactly the same candidate windows, so any difference
is attributable to the scoring/ranking, not to the proposal set.

Methods
    Semantic Only            frozen Qwen3-VL-Embedding patch score
    Geometry Only            logistic model on AGSE features
    Linear Fusion            alpha*S_sem + (1-alpha)*S_geo   (alpha on val)
    Reliability-Aware Fusion (1-lam*q_g)*S_sem + lam*q_g*S_geo (lam on val)

Candidate labels (strict):
    positive : IoU(window, GT) >= 0.5
    negative : window of a non-vortex image (image-level non-vortex label)
    ignore   : everything else (an unannotated window of a vortex image is NOT a negative)
A second, weaker-label variant additionally treats windows of vortex images with
IoU < 0.1 as negatives; both are reported because the first is rigorous but may
not teach a within-image ranking, while the second does but assumes the
unannotated area contains no vortex.

Outputs
    results/phase3_fusion/candidates_{scale}.parquet|.csv
    results/phase3_fusion/fusion_predictions.csv
    results/phase3_fusion/fusion_ablation.csv
    results/phase3_fusion/ranking_auc.csv
    reports/Fusion_Experiment_Report.md

Usage: python experiments/phase3_fusion.py --scale medium
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import box_iou, save_csv, load_config, setup_logging  # noqa: E402
from evaluation.localization_metrics import (  # noqa: E402
    ImagePrediction,
    best_iou_at_k,
    pointing_at_k,
    recall_at_k,
)
from fusion.linear_fusion import (  # noqa: E402
    fusion_linear,
    fusion_reliability,
    within_image_ranking_auc,
)
from fusion.semantic_scoring import DEFAULT_SEMANTIC, SECOND_SEMANTIC, load_semantic  # noqa: E402
from proposals.sliding_windows import rank_topk  # noqa: E402

OUT = ROOT / "results" / "phase3_fusion"
GEOM = ROOT / "results" / "phase1_geometry"
IOU_THRS = [0.3, 0.5, 0.75]
EXCLUDE_PREFIX = ("img_", "winding_center", "reliab_", "q_g", "geom_ok", "fov_frac", "area")
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def geometry_columns(df: pd.DataFrame) -> list[str]:
    """Whitelist of AGSE features.

    Only columns coming from the geometry feature table are admissible.  The
    merged candidate table also contains label/derived columns (y_strict,
    is_positive, iou_gt, sem_score, ...); letting those into the feature matrix
    would leak the labels (this was caught by an audit replicate and is the
    reason the function is a whitelist, not a filter).
    """
    excluded = {"xmin", "ymin", "xmax", "ymax", "item_id", "patch_id", "image_id",
                "patch_size", "fov_frac", "sem_score", "sem_score_z", "semantic_bank",
                "iou_gt", "is_positive", "is_negative_image", "y_strict", "y_weak",
                "geo_score", "geo_score_strict", "geo_score_weak", "split", "cand_id",
                "label", "set", "source"}
    cols = []
    for c in df.columns:
        if c in excluded or df[c].dtype == object:
            continue
        if c.startswith(EXCLUDE_PREFIX):
            continue
        cols.append(c)
    return cols


def build_candidates(cfg, scale: str, bank: str, method: str) -> pd.DataFrame:
    base = Path(cfg["paths"]["base_results"])
    sem = load_semantic(base, scale, bank, method)
    geo = pd.read_csv(GEOM / f"geometry_features_{scale}.csv")
    df = sem.merge(geo.drop(columns=["image_id", "set"], errors="ignore"),
                   left_on="patch_id", right_on="item_id", how="left", suffixes=("", "_g"))
    split = pd.read_csv(Path(cfg["paths"]["out_data"]) / "splits" / "data_split.csv")
    smap = dict(zip(split["image_id"], split["split"]))
    df["split"] = df["image_id"].map(smap)
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    is_pos = np.zeros(len(df), bool)
    ious = np.zeros(len(df))
    for i, (img, b) in enumerate(zip(df["image_id"], df[["xmin", "ymin", "xmax", "ymax"]].to_numpy())):
        g = gt.get(img)
        if g is None:
            ious[i] = 0.0
            continue
        v = box_iou(b, g)
        ious[i] = v
        is_pos[i] = v >= 0.5
    df["iou_gt"] = ious
    df["is_positive"] = is_pos
    df["is_negative_image"] = df["image_id"].isin(
        set(pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")["image_id"]))
    # strict label: negative only for windows of non-vortex images
    df["y_strict"] = np.where(df["is_positive"], 1, np.where(df["is_negative_image"], 0, -1))
    # weak label: also treat low-IoU windows of vortex images as negative
    df["y_weak"] = np.where(df["is_positive"], 1,
                            np.where(df["iou_gt"] < 0.1, 0, -1))
    return df


def fit_geometry_scorer(train: pd.DataFrame, cols, label_col: str, seed: int = 0):
    tr = train[train[label_col] >= 0]
    med = tr[cols].median()
    X = tr[cols].fillna(med).replace([np.inf, -np.inf], 0.0)
    y = tr[label_col].to_numpy(int)
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))
    model.fit(X, y)
    return model, med


def apply_geometry_scorer(model, med, df: pd.DataFrame, cols) -> np.ndarray:
    X = df[cols].fillna(med).replace([np.inf, -np.inf], 0.0)
    return model.decision_function(X)


def predict_and_eval(df: pd.DataFrame, score_col: str, split_name: str, gt: dict,
                     neg_ids: set, iou_thr: float = 0.3, topk: int = 5) -> dict:
    sub = df[df["split"] == split_name]
    preds: dict[str, ImagePrediction] = {}
    for image_id, g in sub.groupby("image_id"):
        boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        scores = g[score_col].to_numpy(float)
        top_b, top_s, _ = rank_topk(boxes, scores, iou_thr, topk)
        preds[image_id] = ImagePrediction(image_id, top_b, top_s)
    gt_sp = {i: [b] for i, b in gt.items() if i in preds}
    out = {"n_images": len(gt_sp)}
    for k in (1, 3, 5):
        for t in IOU_THRS:
            out[f"recall@{k}_iou{t}"] = round(float(np.mean(list(recall_at_k(preds, gt_sp, k, t).values()))), 4) if gt_sp else float("nan")
        out[f"pointing@{k}"] = round(float(np.mean(list(pointing_at_k(preds, gt_sp, k).values()))), 4) if gt_sp else float("nan")
    bi = best_iou_at_k(preds, gt_sp, 5)
    out["mean_best_iou@5"] = round(float(np.mean(list(bi.values()))), 4) if bi else float("nan")
    out["median_best_iou@5"] = round(float(np.median(list(bi.values()))), 4) if bi else float("nan")
    # false positives on non-vortex test images: number of images with top-1 above the
    # score threshold that reaches the median of the positive images (diagnostic only)
    neg_scores = [preds[i].scores[0] for i in neg_ids if i in preds and preds[i].scores]
    pos_scores = [preds[i].scores[0] for i in gt_sp if i in preds and preds[i].scores]
    if neg_scores and pos_scores:
        thr = float(np.median(pos_scores))
        out["fp_rate_neg_images"] = round(float(np.mean([s >= thr for s in neg_scores])), 4)
        out["n_neg_images"] = len(neg_scores)
        out["fp_threshold_note"] = "median top-1 score of positive test images"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="medium")
    ap.add_argument("--bank", default=DEFAULT_SEMANTIC[0])
    ap.add_argument("--method", default=DEFAULT_SEMANTIC[1])
    ap.add_argument("--seed", type=int, default=20261113)
    args = ap.parse_args()
    cfg = load_config("baseline.yaml")
    log = setup_logging("phase3_fusion", cfg["paths"]["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)

    df = build_candidates(cfg, args.scale, args.bank, args.method)
    cols = geometry_columns(df)
    # hard guarantee: no label / semantic column may enter the geometry feature matrix
    forbidden = {"y_strict", "y_weak", "is_positive", "iou_gt", "sem_score", "is_negative_image"}
    assert not (set(cols) & forbidden), f"label leakage: {set(cols) & forbidden}"
    log.info("candidates: %d windows, %d geometry features, labels strict(+%d,-%d,ignore %d)",
             len(df), len(cols), int((df.y_strict == 1).sum()), int((df.y_strict == 0).sum()),
             int((df.y_strict == -1).sum()))
    save_csv(OUT / f"candidates_{args.scale}_summary.csv",
             [{"n_windows": len(df), "n_features": len(cols),
               "pos": int((df.y_strict == 1).sum()), "neg_strict": int((df.y_strict == 0).sum()),
               "ignore_strict": int((df.y_strict == -1).sum()),
               "neg_weak": int((df.y_weak == 0).sum())}])

    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    neg_all = set(pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")["image_id"])
    neg_test = {i for i in neg_all if (df.loc[df.image_id == i, "split"] == "test").any()}

    # ---------- geometry scorers ----------
    train = df[df["split"] == "train"]
    scorers = {}
    for variant in ("strict", "weak"):
        model, med = fit_geometry_scorer(train, cols, f"y_{variant}", seed=args.seed)
        df[f"geo_score_{variant}"] = apply_geometry_scorer(model, med, df, cols)
        scorers[variant] = (model, med)
    val = df[df["split"] == "val"]
    for variant in ("strict", "weak"):
        v_auc = within_image_ranking_auc(val, f"geo_score_{variant}", label_col="is_positive")
        t_auc = within_image_ranking_auc(df[df.split == "test"], f"geo_score_{variant}", label_col="is_positive")
        log.info("geometry scorer %s: val within-image AUC=%.3f test=%.3f", variant, v_auc, t_auc)

    # ---------- calibration ----------
    for c in ["sem_score", "geo_score_strict", "geo_score_weak"]:
        g = df.groupby("image_id")[c]
        med = g.transform("median")
        iqr = (g.transform(lambda s: s.quantile(0.75)) - g.transform(lambda s: s.quantile(0.25))).clip(lower=1e-6)
        df[f"{c}_z"] = (df[c] - med) / iqr

    # ---------- select variant / alpha / lambda on validation ----------
    def val_recall5(col: str) -> float:
        m = predict_and_eval(df, col, "val", gt, set(), iou_thr=0.3)
        return m["recall@5_iou0.3"]

    best = {"variant": None, "alpha": None, "lambda": None, "score": -1}
    sel_rows = []
    for variant in ("strict", "weak"):
        geo_z = df[f"geo_score_{variant}_z"].to_numpy()
        sem_z = df["sem_score_z"].to_numpy()
        for a in ALPHAS:
            df["_s"] = fusion_linear(sem_z, geo_z, a)
            r = val_recall5("_s")
            sel_rows.append({"variant": variant, "kind": "linear", "alpha": a, "lambda": None,
                             "val_recall@5_iou0.3": r})
            if r > best["score"]:
                best = {"variant": variant, "alpha": a, "lambda": None, "score": r}
        q = df["q_g"].fillna(0.0).clip(0, 1).to_numpy()
        for l in LAMBDAS:
            df["_s"] = fusion_reliability(sem_z, geo_z, q, l)
            r = val_recall5("_s")
            sel_rows.append({"variant": variant, "kind": "reliability", "alpha": None, "lambda": l,
                             "val_recall@5_iou0.3": r})
            if r > best["score"]:
                best = {"variant": variant, "alpha": None, "lambda": l, "score": r}
    save_csv(OUT / "fusion_selection_val.csv", sel_rows)
    log.info("selected on val: %s", best)

    # ---------- final scores ----------
    geo_z = df[f"geo_score_{best['variant']}_z"].to_numpy()
    sem_z = df["sem_score_z"].to_numpy()
    q = df["q_g"].fillna(0.0).clip(0, 1).to_numpy()
    df["S_semantic"] = sem_z
    df["S_geometry"] = geo_z
    df["S_linear_best"] = fusion_linear(sem_z, geo_z, best["alpha"] if best["alpha"] is not None else 0.5)
    df["S_reliability_best"] = fusion_reliability(sem_z, geo_z, q, best["lambda"] if best["lambda"] is not None else 0.5)
    # conventional fixed 0.5/0.5 linear fusion for reference
    df["S_linear_050"] = fusion_linear(sem_z, geo_z, 0.5)

    methods = {
        "E0_SemanticOnly": "S_semantic",
        "E1_GeometryOnly": "S_geometry",
        "E2_LinearFusion": "S_linear_best",
        "E3_ReliabilityFusion": "S_reliability_best",
        "E2b_Linear050": "S_linear_050",
    }
    rows, rank_rows = [], []
    for name, col in methods.items():
        for split_name in ("val", "test"):
            m = predict_and_eval(df, col, split_name, gt, neg_test, iou_thr=0.3)
            m.update({"method": name, "split": split_name, "score_col": col, "scale": args.scale})
            rows.append(m)
        for split_name in ("val", "test"):
            for variant_lbl, lab in (("strict", "is_positive"),):
                a = within_image_ranking_auc(df[df.split == split_name], col, label_col=lab)
                rank_rows.append({"method": name, "split": split_name,
                                  "within_image_auc": round(float(a), 4) if np.isfinite(a) else None})
    met = pd.DataFrame(rows)
    save_csv(OUT / "fusion_ablation.csv", met.to_dict("records"))
    save_csv(OUT / "ranking_auc.csv", rank_rows)

    # ---------- predictions of the best fusion for later phases ----------
    preds = []
    for image_id, g in df[df.split.isin(["val", "test"])].groupby("image_id"):
        boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        for name, col in methods.items():
            scores = g[col].to_numpy(float)
            top_b, top_s, idx = rank_topk(boxes, scores, 0.3, 5)
            for r, (b, s) in enumerate(zip(top_b, top_s), start=1):
                preds.append({"method": name, "image_id": image_id, "split": g["split"].iloc[0],
                              "rank": r, "xmin": round(b[0], 2), "ymin": round(b[1], 2),
                              "xmax": round(b[2], 2), "ymax": round(b[3], 2), "score": round(s, 5)})
    save_csv(OUT / "fusion_predictions.csv", preds)

    # keep the scored candidate table for the refinement phase (csv is large but portable)
    keep = ["image_id", "patch_id", "split", "xmin", "ymin", "xmax", "ymax", "iou_gt",
            "is_positive", "is_negative_image", "y_strict", "y_weak", "sem_score",
            "geo_score_strict", "geo_score_weak", "q_g", "S_semantic", "S_geometry",
            "S_linear_best", "S_reliability_best", "S_linear_050"]
    save_csv(OUT / f"scored_candidates_{args.scale}.csv", df[keep].to_dict("records"))
    write_report(cfg, met, rank_rows, best, sel_rows, df, args, log)
    log.info("phase 3 fusion done")
    print("PHASE3_OK")


def write_report(cfg, met, rank_rows, best, sel_rows, df, args, log):
    rep = Path(cfg["paths"]["out_reports"])
    test = met[met.split == "test"]
    val = met[met.split == "val"]
    ra = pd.DataFrame(rank_rows)
    ra_test = ra[ra.split == "test"]

    L = ["# Fusion Experiment Report（语义—几何融合）\n",
         f"候选集：**固定滑窗**（scale={args.scale}），所有方法使用完全相同的候选窗口、"
         "相同的 NMS(IoU 0.3) 与 Top-5 流程。语义分支使用冻结的 Qwen3-VL-Embedding-2B，"
         "几何分支使用 AGSE 特征 + 逻辑回归。\n",
         "## 1. 验证集上的选择\n",
         f"- 选中的配置：variant=`{best['variant']}`，"
         f"alpha={best['alpha'] if best['alpha'] is not None else '-'}，"
         f"lambda={best['lambda'] if best['lambda'] is not None else '-'}"
         f"（按验证集 Recall@5 / IoU0.3 选择）。",
         "- 选择过程见 `results/phase3_fusion/fusion_selection_val.csv`。\n",
         "## 2. 固定候选集上的公平对比（测试集）\n",
         "| 方法 | Recall@1@0.3 | Recall@5@0.3 | Recall@5@0.5 | Recall@5@0.75 | Pointing@1 | mean best IoU@5 | 图内排序 AUC |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in test.sort_values("method").iterrows():
        ra_v = ra_test[ra_test.method == r["method"]]["within_image_auc"]
        L.append(f"| {r['method']} | {r['recall@1_iou0.3']} | {r['recall@5_iou0.3']} | "
                 f"{r['recall@5_iou0.5']} | {r['recall@5_iou0.75']} | {r['pointing@1']} | "
                 f"{r['mean_best_iou@5']} | {ra_v.iloc[0] if len(ra_v) else float('nan')} |")
    L.append("\n验证集数值：\n")
    L.append("| 方法 | Recall@5@0.3 | Recall@5@0.5 | Pointing@1 | mean best IoU@5 |")
    L.append("|---|---|---|---|---|")
    for _, r in val.sort_values("method").iterrows():
        L.append(f"| {r['method']} | {r['recall@5_iou0.3']} | {r['recall@5_iou0.5']} | "
                 f"{r['pointing@1']} | {r['mean_best_iou@5']} |")
    # paired deltas vs semantic only
    base = test[test.method == "E0_SemanticOnly"]
    L.append("\n## 3. 相对语义基线的配对差异（测试集，同图配对）\n")
    L.append("| 方法 | ΔRecall@5@0.3 | Δmean IoU@5 | ΔPointing@1 |")
    L.append("|---|---|---|---|")
    for _, r in test[test.method != "E0_SemanticOnly"].iterrows():
        if base.empty:
            continue
        b = base.iloc[0]
        L.append(f"| {r['method']} | {r['recall@5_iou0.3'] - b['recall@5_iou0.3']:+.3f} | "
                 f"{r['mean_best_iou@5'] - b['mean_best_iou@5']:+.3f} | "
                 f"{r['pointing@1'] - b['pointing@1']:+.3f} |")
    L.append("\n（逐图配对 bootstrap 置信区间与 McNemar 检验见 Phase 8 的统计部分。）\n")
    L.append("## 4. 候选标签与样本量\n")
    L.append(f"- 候选窗口总数：{len(df)}；正样本（IoU≥0.5）：{int((df.y_strict == 1).sum())}；"
             f"严格负样本（非涡旋图像窗口）：{int((df.y_strict == 0).sum())}；"
             f"忽略（涡旋图像中 IoU<0.5 的窗口）：{int((df.y_strict == -1).sum())}。")
    L.append("- 严格标签下，涡旋图像里未标注的窗口一律视为 **ignore**，不当作负样本，"
             "这符合“标注不完整时不得把未标注区域当背景”的要求。")
    L.append("- 弱标签变体把 IoU<0.1 的涡旋图像窗口当作负样本，用于测试“是否需要图内负样本才能学到排序”。\n")
    L.append("## 5. 结论\n")
    g = test[test.method == "E1_GeometryOnly"]
    f = test[test.method == "E2_LinearFusion"]
    s = test[test.method == "E0_SemanticOnly"]
    if not (g.empty or f.empty or s.empty):
        d_r5 = float(f.iloc[0]["recall@5_iou0.3"] - s.iloc[0]["recall@5_iou0.3"])
        d_iou = float(f.iloc[0]["mean_best_iou@5"] - s.iloc[0]["mean_best_iou@5"])
        if d_r5 > 0.02 and d_iou > 0.005:
            verdict = "融合在固定候选集上优于语义基线（正向增益）。"
        elif d_r5 < -0.02:
            verdict = "融合**不如**语义基线（负向），几何分支引入了噪声。"
        else:
            verdict = "融合与语义基线差异在噪声范围内，未观察到稳定增益。"
        L.append(f"- Recall@5@0.3: 语义 {float(s.iloc[0]['recall@5_iou0.3']):.3f} → 融合 "
                 f"{float(f.iloc[0]['recall@5_iou0.3']):.3f}（Δ={d_r5:+.3f}）；"
                 f"mean best IoU: {float(s.iloc[0]['mean_best_iou@5']):.3f} → "
                 f"{float(f.iloc[0]['mean_best_iou@5']):.3f}（Δ={d_iou:+.3f}）。")
        L.append(f"- Gate 2 判定：{verdict}")
    L.append("\n## 6. 解释与限制\n")
    L.append("1. 测试集只有 30 张有框图像，Recall@5 的最小可分辨差异约为 0.033，"
             "小幅增益（<0.05）不足以判定有效。")
    L.append("2. 几何分支的训练负样本主要来自非涡旋图像，模型可能学到“图像级”而非“区域级”的判别；"
             "`ranking_auc.csv` 中的图内排序 AUC 正是用来检测这一点。")
    L.append("3. 可靠性权重使用 `q_g`，而 Phase 2 已发现真涡旋的 `q_g` 反而更低，"
             "因此可靠性融合预期会偏向语义分支——这是本实验要验证的否定性假设。")
    (rep / "Fusion_Experiment_Report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

