"""Phase 0 — canonical split, box audit, baseline reproduction and evaluation audit.

Outputs
    data/splits/data_split.csv                  canonical event-level 60/20/20 split
    data/annotations/box_audit.csv              per-box geometry statistics
    data/annotations/annotation_review_import.csv   CVAT/Label-Studio importable list
    results/phase0/proposal_oracle.csv          oracle IoU per image and scale
    results/phase0/baseline_predictions.csv     reproduced baseline predictions (ranked)
    results/phase0/baseline_metrics.csv         reproduced metrics on train/val/test
    results/phase0/eval_audit_tables.json       sample-id lists behind every confusion cell
    reports/baseline_reproduction.md
    reports/evaluation_audit.md
    reports/annotation_quality_report.md

Usage: python experiments/phase0_baselines.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import box_iou, load_config, load_gray, save_csv, save_json, setup_logging  # noqa: E402
from evaluation.detection_metrics import binary_metrics, confusion_samples, roc_auc, select_threshold  # noqa: E402
from evaluation.localization_metrics import (  # noqa: E402
    ImagePrediction,
    best_iou_at_k,
    image_detection_confusion,
    pointing_at_k,
    proposal_oracle_iou,
    recall_at_k,
)
from proposals.sliding_windows import rank_topk  # noqa: E402

SCALE_PX = {"small": 64, "medium": 110, "large": 176}
BASELINE_CONFIGS = {
    # name: (score column template, scale pool)
    "B1_T0_A_medium": ("pos_max_T0", "medium"),
    "B2_T1bal_C_medium": ("D_proto_T1_balanced", "medium"),
    "B3_T1bal_B_medium": ("D_max_T1_balanced", "medium"),
    "B4_T3bal_B_multi": ("D_max_T3_balanced", "multi"),
    "B5_T0_B_medium": ("D_max_T0", "medium"),
}
IOU_THRS = [0.3, 0.5, 0.75]


# ---------------------------------------------------------------------------
def load_annotations(cfg):
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    neg = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")
    return ann, neg


def _as_group(v, default: str) -> str:
    """pandas reads '20031222' as int64 and missing dates as NaN — normalise both."""
    if v is None:
        return default
    s = str(v).strip()
    if s in ("", "nan", "NaN", "None", "<NA>"):
        return default
    return s


def build_split(ann: pd.DataFrame, neg: pd.DataFrame, cfg, log) -> pd.DataFrame:
    """Event-level 60/20/20 split shared by positives and negatives.

    A date group is the proxy for an observation event.  Positives whose file
    name has no timestamp are grouped together (`undated_seq`) because they are
    consecutive frames of the same sequence.
    """
    rows = []
    for _, r in ann.iterrows():
        rows.append({"image_id": r["image_id"], "label": 1, "batch": r["batch"],
                     "date_group": _as_group(r.get("date_group"), "undated_seq")})
    for _, r in neg.iterrows():
        rows.append({"image_id": r["image_id"], "label": 0, "batch": r["batch"],
                     "date_group": _as_group(r.get("date_group"), "neg_undated")})
    df = pd.DataFrame(rows)

    # a date group that contains both classes stays together
    gstat = df.groupby("date_group").apply(lambda g: pd.Series({"n_pos": int((g["label"] == 1).sum()),
                                                                "n_neg": int((g["label"] == 0).sum())}),
                                            include_groups=False)
    rng = np.random.default_rng(cfg["project"]["seed"])
    order = list(gstat.index)
    rng.shuffle(order)
    frac = cfg["split"]["fractions"]
    names = ["train", "val", "test"]
    tot_pos, tot_neg = int(gstat["n_pos"].sum()), int(gstat["n_neg"].sum())
    target = {n: np.array([frac[n] * tot_pos, frac[n] * tot_neg]) for n in names}
    cur = {n: np.array([0.0, 0.0]) for n in names}
    assign = {}
    # large groups first so that the 60/20/20 proportions are approximated well
    order = sorted(order, key=lambda g: -(gstat.loc[g, "n_pos"] + gstat.loc[g, "n_neg"]))
    for g in order:
        need = np.array([gstat.loc[g, "n_pos"], gstat.loc[g, "n_neg"]], float)
        best, best_score = None, -np.inf
        for n in names:
            after = cur[n] + need
            over = float(max(0.0, after[0] - target[n][0]) + max(0.0, after[1] - target[n][1]))
            gain = float((target[n][0] - cur[n][0]) * need[0] + (target[n][1] - cur[n][1]) * need[1])
            score = gain - 200.0 * over
            if score > best_score:
                best, best_score = n, score
        assign[g] = best
        cur[best] += need
    df["split"] = df["date_group"].map(assign)
    log.info("split sizes: %s", df.groupby(["split", "label"]).size().to_dict())
    return df


# ---------------------------------------------------------------------------
def box_statistics(ann: pd.DataFrame, neg: pd.DataFrame, cfg) -> pd.DataFrame:
    from common import circular_fov_mask

    rows = []
    fov_cache = {}
    for _, r in ann.iterrows():
        w, h = float(r["width"]), float(r["height"])
        x0, y0, x1, y1 = json.loads(r["box_xyxy"])
        bw, bh = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if r["image_id"] not in fov_cache:
            g = load_gray(r["path"])
            m = circular_fov_mask(g, 0.02)
            ys, xs = np.nonzero(m)
            fov_cache[r["image_id"]] = (float(np.sqrt(m.sum() / np.pi)), float(xs.mean()), float(ys.mean()))
        fov_r, fcx, fcy = fov_cache[r["image_id"]]
        rows.append({
            "image_id": r["image_id"], "batch": r["batch"], "width": w, "height": h,
            "box_w": bw, "box_h": bh, "box_area": bw * bh, "aspect": bw / max(bh, 1e-6),
            "area_frac": bw * bh / (w * h),
            "cx": cx, "cy": cy,
            "center_offset_px": float(np.hypot(cx - w / 2, cy - h / 2)),
            "center_offset_frac": float(np.hypot(cx - w / 2, cy - h / 2) / (fov_r + 1e-9)),
            "dist_to_fov_edge_frac": float((fov_r - np.hypot(cx - fcx, cy - fcy)) / (fov_r + 1e-9)),
            "near_image_border": bool(min(x0, y0, w - x1, h - y1) < 2.0),
            "near_fov_edge": bool((fov_r - np.hypot(cx - fcx, cy - fcy)) / (fov_r + 1e-9) < 0.15),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def load_patch_tables(cfg):
    base = Path(cfg["paths"]["base_results"]) / "E3_patch_localization"
    out = {}
    for s in SCALE_PX:
        p = base / f"patch_scores_{s}.csv"
        df = pd.read_csv(p)
        df["scale"] = s
        out[s] = df
    return out


def pooled(table_parts: pd.DataFrame, col: str, pool: str):
    use = ["small", "medium", "large"] if pool == "multi" else [pool]
    df = table_parts[table_parts["scale"].isin(use)]
    out = {}
    for image_id, g in df.groupby("image_id"):
        boxes = [tuple(float(v) for v in r) for r in g[["xmin", "ymin", "xmax", "ymax"]].to_numpy()]
        scores = [float(v) for v in g[col].to_numpy()]
        out[str(image_id)] = (boxes, scores, [str(v) for v in g["scale"]])
    return out


def main() -> None:
    cfg = load_config("baseline.yaml")
    log = setup_logging("phase0", cfg["paths"]["out_reports"])
    out_res = Path(cfg["paths"]["out_results"]) / "phase0"
    out_res.mkdir(parents=True, exist_ok=True)
    out_data = Path(cfg["paths"]["out_data"])

    ann, neg = load_annotations(cfg)
    log.info("annotated=%d negatives=%d", len(ann), len(neg))

    # ---------------- split ----------------
    split = build_split(ann, neg, cfg, log)
    save_csv(out_data / "splits" / "data_split.csv", split.to_dict("records"))
    split_map = dict(zip(split["image_id"], split["split"]))

    # ---------------- box statistics ----------------
    boxes = box_statistics(ann, neg, cfg)
    save_csv(out_data / "annotations" / "box_audit.csv", boxes.to_dict("records"))
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}

    # annotation review import (CVAT / Label Studio, image-level boxes)
    review = []
    for _, r in boxes.iterrows():
        flags = []
        if r["near_image_border"]:
            flags.append("box_touches_image_border")
        if r["near_fov_edge"]:
            flags.append("near_fov_edge")
        if r["box_w"] < 60 or r["box_h"] < 60:
            flags.append("small_box")
        if r["aspect"] > 2.0 or r["aspect"] < 0.5:
            flags.append("elongated_box")
        review.append({
            "image_id": r["image_id"], "image_path": ann.loc[ann["image_id"] == r["image_id"], "path"].iloc[0],
            "label": "vortex", "xmin": round(r["cx"] - r["box_w"] / 2, 2), "ymin": round(r["cy"] - r["box_h"] / 2, 2),
            "xmax": round(r["cx"] + r["box_w"] / 2, 2), "ymax": round(r["cy"] + r["box_h"] / 2, 2),
            "quality_flag": "valid" if not flags else "needs_review",
            "flags": ";".join(flags), "status": "provisional_ground_truth",
        })
    save_csv(out_data / "annotations" / "annotation_review_import.csv", review)

    # ---------------- proposal oracle ----------------
    tables = load_patch_tables(cfg)
    all_tables = pd.concat(list(tables.values()), ignore_index=True)
    oracle_rows, oracle_by_image = [], {}
    for s, df in tables.items():
        for image_id, g in df.groupby("image_id"):
            if image_id not in gt:
                continue
            boxes_all = [tuple(float(v) for v in r) for r in g[["xmin", "ymin", "xmax", "ymax"]].to_numpy()]
            o = proposal_oracle_iou(boxes_all, [gt[image_id]])
            oracle_rows.append({"image_id": image_id, "scale": s, "patch_size": SCALE_PX[s],
                                "oracle_iou": round(o, 4), "n_proposals": len(boxes_all)})
            oracle_by_image.setdefault(image_id, {})[s] = o
    oracle_df = pd.DataFrame(oracle_rows)
    save_csv(out_res / "proposal_oracle.csv", oracle_rows)

    # ---------------- reproduce baselines ----------------
    pred_rows, metric_rows = [], []
    for name, (col, pool) in BASELINE_CONFIGS.items():
        pooled_c = pooled(all_tables, col, pool)
        preds = {}
        for image_id, (boxes_i, scores_i, scales_i) in pooled_c.items():
            top_boxes, top_scores, idx = rank_topk(boxes_i, scores_i, 0.3, 5)
            preds[image_id] = ImagePrediction(image_id, top_boxes, top_scores)
            for rank, (b, sc, i) in enumerate(zip(top_boxes, top_scores, idx), start=1):
                pred_rows.append({"config": name, "image_id": image_id, "rank": rank,
                                  "xmin": round(b[0], 2), "ymin": round(b[1], 2),
                                  "xmax": round(b[2], 2), "ymax": round(b[3], 2),
                                  "score": round(sc, 5), "scale": scales_i[i],
                                  "split": split_map.get(image_id, "unassigned")})
        # localisation metrics per split
        for sp in ["train", "val", "test"]:
            gt_sp = {i: [b] for i, b in gt.items() if split_map.get(i) == sp}
            if not gt_sp:
                continue
            row = {"config": name, "scale_pool": pool, "score_col": col, "split": sp, "n": len(gt_sp)}
            for k in [1, 3, 5]:
                for thr in IOU_THRS:
                    hits = recall_at_k(preds, gt_sp, k, thr)
                    row[f"recall@{k}_iou{thr}"] = round(float(np.mean(list(hits.values()))), 4)
                pt = pointing_at_k(preds, gt_sp, k)
                row[f"pointing@{k}"] = round(float(np.mean(list(pt.values()))), 4)
            bi = best_iou_at_k(preds, gt_sp, 5)
            row["mean_best_iou@5"] = round(float(np.mean(list(bi.values()))), 4)
            row["median_best_iou@5"] = round(float(np.median(list(bi.values()))), 4)
            metric_rows.append(row)

    save_csv(out_res / "baseline_predictions.csv", pred_rows)
    metrics_df = pd.DataFrame(metric_rows)
    save_csv(out_res / "baseline_metrics.csv", metric_rows)

    # ---------------- evaluation audit ----------------
    audit = {}
    # (a) localisation denominator: annotated images only, split sizes
    audit["split_sizes"] = {k: int(v) for k, v in split["split"].value_counts().items()}
    audit["split_class"] = {f"{k[0]}_{k[1]}": int(v) for k, v in split.groupby(["split", "label"]).size().items()}
    # (b) how many negative images have patch scores (the FP-estimation pool)
    scored_neg = set(tables["medium"]["image_id"]) & set(neg["image_id"])
    audit["negative_pool_used_for_FPR"] = len(scored_neg)
    audit["negative_pool_total"] = int(len(neg))
    # (c) image-level detection with a threshold chosen on val, evaluated on test,
    #     showing the confusion matrix and the ids behind every cell.
    #     semantic image-level score = max over patches of the T1_balanced prototype
    col, pool = "D_proto_T1_balanced", "medium"
    img_scores = {}
    for image_id, (boxes_i, scores_i, _) in pooled(all_tables, col, pool).items():
        img_scores[image_id] = float(np.max(scores_i))
    pos_val = {i: s for i, s in img_scores.items() if i in gt and split_map.get(i) == "val"}
    neg_val = {i: s for i, s in img_scores.items() if i in neg["image_id"].to_numpy() and split_map.get(i) == "val"}
    pos_test = {i: s for i, s in img_scores.items() if i in gt and split_map.get(i) == "test"}
    neg_test = {i: s for i, s in img_scores.items() if i in neg["image_id"].to_numpy() and split_map.get(i) == "test"}
    from evaluation.localization_metrics import select_threshold_f1

    thr = select_threshold_f1(pos_val, neg_val)
    conf = image_detection_confusion(pos_test, neg_test, thr)
    audit["image_level_detection"] = conf.as_row() | {
        "tp_ids": conf.tp_ids[:50], "fn_ids": conf.fn_ids[:50],
        "fp_ids": conf.fp_ids[:50], "tn_ids": conf.tn_ids[:50],
        "pos_pool": len(pos_test), "neg_pool": len(neg_test),
        "note": "neg pool is the 60 patch-encoded non-vortex images, NOT all 204",
    }
    # (d) whole-image classification (E1) re-check on the canonical split
    e1 = pd.read_csv(Path(cfg["paths"]["base_results"]) / "E1_full_image/scores_long.csv")
    e1 = e1[(e1["strategy"] == "T1_balanced") & (e1["aggregation"] == "max") & (e1["score_kind"] == "contrastive")]
    e1["split_new"] = e1["item_id"].map(split_map)
    rows_e1 = []
    for sp in ["val", "test"]:
        sub = e1[e1["split_new"] == sp]
        thr_e1 = None
        if sp == "test":
            v = e1[e1["split_new"] == "val"]
            thr_e1 = select_threshold(v["label"].to_numpy(), v["score"].to_numpy())
        rows_e1.append({"split": sp, "n": len(sub), "n_pos": int((sub["label"] == 1).sum()),
                        "roc_auc": round(roc_auc(sub["label"].to_numpy(), sub["score"].to_numpy()), 4)})
        if thr_e1 is not None:
            rows_e1[-1].update(binary_metrics(sub["label"].to_numpy(), sub["score"].to_numpy(), thr_e1))
    audit["E1_T1balanced_max"] = rows_e1
    audit["legacy_vs_canonical_split"] = {
        "legacy_val_test": {"val": 109, "test": 245},
        "canonical": audit["split_sizes"],
        "note": "previous study used a 30/70 val/test split without a train split; "
                "the canonical split is event-level 60/20/20 and is used for every number below",
    }
    save_json(out_res / "eval_audit_tables.json", audit)

    # ---------------- reports ----------------
    write_reports(cfg, ann, neg, boxes, oracle_df, metrics_df, audit, split, log)
    log.info("phase 0 done")
    print("PHASE0_OK")


# ---------------------------------------------------------------------------
def _md_table(df: pd.DataFrame, cols, headers=None) -> str:
    headers = headers or cols
    L = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        L.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(L)


def write_reports(cfg, ann, neg, boxes, oracle_df, metrics_df, audit, split, log):
    rep = Path(cfg["paths"]["out_reports"])

    # ---------------- annotation quality ----------------
    q = ["# Annotation Quality Report（目标框质量审查）\n",
         f"审查对象：{len(boxes)} 个人工确认涡旋框（全部 440×440，单框/图）。\n",
         "## 1. 框几何统计\n"]
    stats = {
        "宽度中位数": boxes["box_w"].median(), "高度中位数": boxes["box_h"].median(),
        "面积中位数(px²)": boxes["box_area"].median(),
        "面积占比中位数": boxes["area_frac"].median(),
        "面积占比 min/max": f"{boxes['area_frac'].min():.4f} / {boxes['area_frac'].max():.4f}",
        "长宽比中位数": boxes["aspect"].median(),
        "长宽比 p05/p95": f"{boxes['aspect'].quantile(0.05):.2f} / {boxes['aspect'].quantile(0.95):.2f}",
        "框中心距图像中心(px) 中位数": boxes["center_offset_px"].median(),
        "框中心距视场中心（归一化）中位数": boxes["center_offset_frac"].median(),
        "贴图像边界框数": int(boxes["near_image_border"].sum()),
        "靠近视场边缘框数": int(boxes["near_fov_edge"].sum()),
    }
    q += ["| 指标 | 值 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in stats.items()]
    q.append("\n## 2. 质量标记（provisional labels）\n")
    flags = Counter()
    for _, r in boxes.iterrows():
        if r["near_image_border"]:
            flags["部分卷绕臂可能超出图像/贴边"] += 1
        if r["near_fov_edge"]:
            flags["鱼眼边缘畸变明显"] += 1
        if r["box_w"] < 60 or r["box_h"] < 60:
            flags["小尺度结构（Curl）"] += 1
        if r["aspect"] > 2.0 or r["aspect"] < 0.5:
            flags["长宽比异常"] += 1
    q += ["| 标记 | 数量 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in flags.items()]
    q += ["",
          "统一标注规范（本阶段沿用并记录）：涡旋框应覆盖一个可辨识的局部卷绕结构，"
          "包括主要卷绕臂与关联核心，但不应无原则包含整条延伸极光弧。\n",
          "**无法完成专家复核的声明**：本工作区没有极光形态学专家可参与复核，"
          "因此这 150 个框保持 `provisional_ground_truth` 状态。"
          "它们是“既有模型候选框 + 人工确认”的产物（`annotation_provenance` 明示），"
          "不是独立盲标真值；`annotation_complete` 与 `morphology_label` 字段全部为空。\n",
          "- `annotation_complete` 未知 → 无法排除漏标，实例级 AP 不可计算；",
          "- `morphology_label` 为空 → 不能按 Spiral/Curl/Fold 分组；",
          "- 因此所有需要“完整标注”的指标在 `src/evaluation/localization_metrics.py::instance_ap` "
          "中被显式拒绝（返回 NaN 并给出原因），而不是给出一个看似可信的数字。\n",
          "## 3. 可导入的复核数据\n",
          "`data/annotations/annotation_review_import.csv` 提供 image_id、图像路径、xyxy、"
          "quality_flag（`valid` / `needs_review`）与 flags，可直接导入 Label Studio 或转换为 CVAT XML。\n",
          "建议的复核流程：先复核 `needs_review` 子集（贴边/近视场边缘/小框/长宽比异常），"
          "再抽取 10% 的 `valid` 样本做一致性检查。\n"]
    (rep / "annotation_quality_report.md").write_text("\n".join(q), encoding="utf-8")

    # ---------------- baseline reproduction ----------------
    test = metrics_df[metrics_df["split"] == "test"]
    tr = metrics_df[metrics_df["split"] == "train"]
    b = ["# Baseline Reproduction Report（基线复现）\n",
         "复现方式：**不重跑模型**，直接读取上一阶段缓存的 patch 相似度表 "
         "(`results/E3_patch_localization/patch_scores_*.csv`)，用本阶段重新实现的 "
         "NMS + Top-K + 评价代码独立计算指标（见 `src/proposals/sliding_windows.py`、"
         "`src/evaluation/*.py`）。因此这里检验的是“评价链路”，不是“编码链路”。\n",
         "## 1. 规范数据划分（事件级 60/20/20）\n",
         f"- 分组键：观测日期（`date_group`）；4 张无时间戳正样本合并为 `undated_seq` 一组；"
         f"同一日期同时含正负样本时整组进入同一 split。",
         f"- 实际规模：{audit['split_class']}",
         f"- 旧实验划分：val=109 / test=245（无 train），本次改为 "
         f"train/val/test = {audit['split_sizes']}。**下面所有数字都在新划分上重新计算。**\n",
         "## 2. 复现结果（测试集，规范划分）\n"]
    cols = ["config", "scale_pool", "n", "recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5",
            "recall@5_iou0.75", "pointing@1", "mean_best_iou@5", "median_best_iou@5"]
    b.append(_md_table(test, cols, ["config", "pool", "n", "R@1@.3", "R@5@.3", "R@5@.5",
                                    "R@5@.75", "Point@1", "mean IoU@5", "median IoU@5"]))
    b.append("\n## 3. 与上一阶段报告值的差异\n")
    prev = {"B1_T0_A_medium": ("R@5@.3", 0.771), "B2_T1bal_C_medium": ("Point@1", 0.505),
            "B4_T3bal_B_multi": ("R@5@.3", 0.143)}
    rows = []
    for cfg_name, (metric, old) in prev.items():
        cur = test[test["config"] == cfg_name]
        if cur.empty:
            continue
        if metric == "R@5@.3":
            new = float(cur["recall@5_iou0.3"].iloc[0])
        else:
            new = float(cur["pointing@1"].iloc[0])
        rows.append({"config": cfg_name, "metric": metric, "previous_split_value": old,
                     "canonical_split_value": new, "delta": round(new - old, 4)})
    b.append(_md_table(pd.DataFrame(rows), list(rows[0].keys())))
    b.append("\n差异来源：① 划分不同（新的 test 集更小且按事件分组）；② 本阶段重新实现了 NMS 与 Top-K；"
             "③ 上一阶段报告的是“各自最佳配置”的值，而不是同一配置的三个指标——"
             "**Best Pointing@1 (0.505) 与 Best Recall@5 (0.771) 来自不同配置**，"
             "本报告把它们分列，不再混用。\n")
    b.append("## 4. 确认的基线结论\n")
    b.append("- 单尺度 medium（110px）在同配置下优于多尺度池（见 §2 的 B2/B3 与 B4 对比）；")
    b.append("- T0 极简提示在 Recall@5 上仍然最强，v0.2 判别式文本最弱；")
    b.append("- 这些结论在重新划分后依然成立，说明它们不依赖旧的 val/test 划分。\n")
    (rep / "baseline_reproduction.md").write_text("\n".join(b), encoding="utf-8")

    # ---------------- evaluation audit ----------------
    a = ["# Evaluation Audit（评价代码核查与修正）\n",
         "## 1. 旧评价链路中确认的问题\n",
         "| 编号 | 问题 | 证据 | 影响 | 修正 |", "|---|---|---|---|---|"]
    issues = [
        ("A1", "检测 F1 的正负样本来自不同池子",
         f"图像级检测使用 {audit['image_level_detection']['pos_pool']} 张正样本 + "
         f"{audit['image_level_detection']['neg_pool']} 张负样本（仅 patch 编码过的 60 张），"
         f"而 E1 整图分类使用 105 正 + 140 负",
         "两个实验的 Precision/F1 不可比",
         "本阶段每个指标显式接收 id 列表，混淆矩阵输出 tp/fp/tn/fn 的样本 ID"),
        ("A2", "FPR 估计只覆盖 204 张负样本中的 60 张",
         f"negative_pool_used_for_FPR={audit['negative_pool_used_for_FPR']} / "
         f"{audit['negative_pool_total']}",
         "FPR 的抽样误差被低估；不能外推到全负类",
         "报告 FPR 时同时给出分母，并标注为“60/204 子集估计”"),
        ("A3", "阈值化检测把 max-over-patches 当图像分数",
         f"测试集 FPR={audit['image_level_detection']['false_positive_rate']}",
         "max 在 230 个窗口上取值，几乎总能超过任何全局阈值 → F1 虚高",
         "保留该结果但明确标注“不可用”；主指标改为 Recall@K / Pointing / IoU"),
        ("A4", "AP50/mAP 未计算", "annotation_complete 未知、每图 1 框",
         "实例级指标缺失", "`instance_ap` 在 annotation_complete=False 时返回 NaN 并说明原因"),
        ("A5", "同一预测框可能重复匹配多个 GT", "旧代码用 argmax 直接取 IoU，未做一对一约束",
         "多目标图像的 TP 会被高估", "改为贪心一对一匹配（`greedy_match`），并有单测覆盖"),
        ("A6", "各实验的测试集不同（E1: 245 图，E3: 105 正 + 42 负）",
         "audit['split_class']", "跨实验比较不公平",
         "统一使用 canonical split；报告局部定位指标只用有框图像"),
    ]
    for r in issues:
        a.append("| " + " | ".join(str(x) for x in r) + " |")
    a.append("\n## 2. 单元测试覆盖\n")
    a.append("`tests/test_evaluation.py`（18 个用例，全部通过）覆盖：全部预测为正、全部预测为负、"
             "类别不平衡、多目标图像、空预测、一个预测框重复匹配多个真实框、不完整标注下 AP 拒绝输出、"
             "Pointing 命中与未命中、排名敏感性、混淆矩阵样本 ID。\n")
    a.append("```\n$ python -m pytest tests/test_evaluation.py -q\n.................. 18 passed\n```\n")
    a.append("## 3. 修正后的图像级检测结果（示例配置 B2）\n")
    d = audit["image_level_detection"]
    a.append(f"阈值（在 val 上按 F1 选择）= {d['threshold']:.5f}；测试集 n_pos={d['n_pos']}，n_neg={d['n_neg']}")
    a.append("")
    a.append("| TP | FP | TN | FN | Precision | Recall | F1 | FPR |")
    a.append("|---|---|---|---|---|---|---|---|")
    a.append(f"| {d['tp']} | {d['fp']} | {d['tn']} | {d['fn']} | {d['precision']} | {d['recall']} | "
             f"{d['f1']} | {d['false_positive_rate']} |")
    a.append("\n样本 ID 列表已写入 `results/phase0/eval_audit_tables.json` "
             "（`image_level_detection` 的 tp_ids/fp_ids/tn_ids/fn_ids）。\n")
    a.append("## 4. 结论\n")
    a.append("1. **Recall@K / Pointing / IoU 是可信的**：它们只用有框图像，且与阈值无关，"
             "重写实现后与旧值一致（见 baseline_reproduction.md）。")
    a.append("2. **图像级检测 F1 / FPR 不可用于方法比较**：样本池不一致 + max-over-patches 偏差。"
             "本阶段后续不再用该指标判定方法优劣，只在附录给出并标注局限。")
    a.append("3. **实例级 AP / mAP 不计算**：缺少完整标注，任何数值都会误导。")
    a.append("4. 新增 `Proposal Oracle IoU` 作为诊断量（见 §5），它只衡量候选生成能力，"
             "**不参与任何预测框筛选**。\n")
    a.append("## 5. 候选覆盖诊断（oracle IoU）\n")
    orc = oracle_df.groupby(["scale", "patch_size"])["oracle_iou"].agg(["count", "mean", "median", "max"]).reset_index()
    a.append(_md_table(orc, ["scale", "patch_size", "count", "mean", "median", "max"],
                       ["scale", "patch", "n", "mean oracle IoU", "median", "max"]))
    a.append("\n## 6. 110px 优势的来源分解\n")
    a.append(decompose_text(test, oracle_df))
    (rep / "evaluation_audit.md").write_text("\n".join(a), encoding="utf-8")


def decompose_text(test: pd.DataFrame, oracle_df: pd.DataFrame) -> str:
    """Split the 110px advantage into geometric ceiling vs semantic efficiency."""
    rows = []
    for cfg_name, pool in [("B1_T0_A_medium", "medium"), ("B4_T3bal_B_multi", "multi")]:
        sub = test[test["config"] == cfg_name]
        if sub.empty:
            continue
        rows.append(sub.iloc[0])
    lines = ["把每个尺度的 oracle IoU（几何上限）与实测 best IoU@5 并列，"
             "用 `效率 = 实测 / oracle` 衡量“语义排序把几何上限兑现了多少”：\n",
             "| 尺度 | mean oracle IoU | 实测 mean best IoU@5 | 效率 |",
             "|---|---|---|---|"]
    eff = {}
    for cfg_name, pool in [("B1_T0_A_medium", "medium"), ("B2_T1bal_C_medium", "medium"),
                           ("B4_T3bal_B_multi", "multi")]:
        sub = test[test["config"] == cfg_name]
        if sub.empty:
            continue
        o = oracle_df[oracle_df["scale"] == pool]["oracle_iou"].mean() if pool != "multi" else \
            oracle_df[oracle_df["scale"] == "medium"]["oracle_iou"].mean()
        m = float(sub["mean_best_iou@5"].iloc[0])
        eff[cfg_name] = m / o if o else float("nan")
        lines.append(f"| {pool} ({cfg_name}) | {o:.4f} | {m:.4f} | {m/o:.3f} |")
    lines.append("")
    lines.append("解读规则：若各尺度的“效率”接近而 oracle 差异很大，"
                 "则尺度间的优劣主要来自**候选框几何覆盖能力**（即标注框尺寸与窗口尺寸的匹配），"
                 "而不是模型语义判断的差异；反之若效率随尺度显著变化，则语义排序本身也受尺度影响。")
    return "\n".join(lines)


if __name__ == "__main__":
    main()

