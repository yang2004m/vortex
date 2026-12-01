"""Phase 1 — candidate-geometry Oracle and Top-K error diagnosis.

All-candidate Oracle  O = max_b IoU(b, gt)  over the fixed candidate set.
It is an upper bound of what *any* re-ranker can achieve, not a Recall.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdg_utils.common import (P, ensure_dirs, fmt, load_config, logger, md_table,  # noqa: E402
                              save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from evaluation.localize import EvalCache  # noqa: E402
from evaluation.metrics import iou  # noqa: E402
from models.differential_scorer import DifferentialScorer  # noqa: E402
from visualization.style import COLORS, save  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "results" / "phase1"


def box_geom(box, gt):
    """Centre offset / GT diagonal, width/height ratios, aspect error, cover flag."""
    gx0, gy0, gx1, gy1 = gt
    gw, gh = gx1 - gx0, gy1 - gy0
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    gcx, gcy = (gx0 + gx1) / 2, (gy0 + gy1) / 2
    diag = float(np.hypot(gw, gh))
    w, h = x1 - x0, y1 - y0
    return {
        "iou": iou(box, gt),
        "centre_offset_rel": float(np.hypot(cx - gcx, cy - gcy) / max(diag, 1e-9)),
        "width_ratio": float(w / max(gw, 1e-9)),
        "height_ratio": float(h / max(gh, 1e-9)),
        "aspect_error": float(abs(np.log((w / max(h, 1e-9)) / max(gw / max(gh, 1e-9), 1e-9)))),
        "covers_gt_centre": int(x0 <= gcx <= x1 and y0 <= gcy <= y1),
    }


def failure_class(best_iou, oracle):
    if best_iou >= 0.5:
        return "hit"
    if oracle >= 0.5:
        return "B_ranking"
    if oracle >= 0.3:
        return "A_geometry"
    return "C_coverage"


def topk_from_scores(boxes, scores, gt, k=5, nms_iou=0.3):
    from data.candidates import topk_boxes
    return topk_boxes(boxes, scores, k=k, iou=nms_iou)


def main() -> None:
    p = ensure_dirs()
    log = logger("phase1_oracle", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("differential")
    data = load_bundle(with_candidates=True)
    V = data.region_z
    T = data.text_t
    pos_cols = data.pos_cols
    neg_cols = data.neg_cols

    # ---------- all-candidate oracle (all 150 positive images) ----------
    per_img = []
    geom_rows = []
    for iid, gts in data.gt.items():
        gt = gts[0]
        rows = data.candidates.rows(iid)
        boxes = data.candidates.idx.iloc[rows][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        ious = np.array([iou(b, gt) for b in boxes])
        o = float(ious.max())
        per_img.append({"image_id": iid, "oracle_iou": o, "n_candidates": len(boxes),
                        "best_candidate_iou": o,
                        "covers_0.3": int(o >= 0.3), "covers_0.5": int(o >= 0.5),
                        "covers_0.75": int(o >= 0.75)})

    O = pd.DataFrame(per_img)
    save_csv(OUT / "oracle_per_image.csv", O)
    oracle_stats = {
        "n_positive_images": int(len(O)),
        "mean_oracle_iou": round(float(O["oracle_iou"].mean()), 4),
        "median_oracle_iou": round(float(O["oracle_iou"].median()), 4),
        "frac_oracle_ge_0.3": round(float((O["oracle_iou"] >= 0.3).mean()), 4),
        "frac_oracle_ge_0.5": round(float((O["oracle_iou"] >= 0.5).mean()), 4),
        "frac_oracle_ge_0.75": round(float((O["oracle_iou"] >= 0.75).mean()), 4),
        "note": "mean Oracle IoU is NOT a Recall upper bound; it is the per-image maximum",
    }

    # ---------- frozen baseline Top-5 ----------
    scorer = DifferentialScorer(T[pos_cols], T[neg_cols], diffs=None, variant="raw")
    for iid, gts in data.gt.items():
        gt = gts[0]
        rows = data.candidates.rows(iid)
        boxes = data.candidates.idx.iloc[rows][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        s = scorer.base_score(data.candidates.emb[rows])
        bx, _ = topk_from_scores(boxes, s, gt, k=5, nms_iou=0.3)
        if not bx:
            continue
        ious = [iou(b, gt) for b in bx]
        best = int(np.argmax(ious))
        g = box_geom(bx[best], gt)
        g.update({"image_id": iid, "method": "E0_frozen", "best_iou_top5": float(ious[best]),
                  "top1_iou": float(ious[0])})
        geom_rows.append(g)

    # ---------- strong baseline D8 predictions (read-only CSDM) ----------
    d8_files = sorted((p["csdm_predictions"] / "D8").glob("fold*_seed0.csv"))
    d8 = pd.concat([pd.read_csv(f) for f in d8_files], ignore_index=True) if d8_files else pd.DataFrame()
    if len(d8):
        top = d8[d8["top_k_after_nms"] == 1].copy()
        top = top.sort_values(["image_id", "score"], ascending=[True, False])
        for iid, g in top.groupby("image_id"):
            if iid not in data.gt:
                continue
            gt = data.gt[iid][0]
            g = g.head(5)
            ious = [iou([r.xmin, r.ymin, r.xmax, r.ymax], gt) for _, r in g.iterrows()]
            best = int(np.argmax(ious))
            r = g.iloc[best]
            gg = box_geom([r.xmin, r.ymin, r.xmax, r.ymax], gt)
            gg.update({"image_id": iid, "method": "E3_strong_D8",
                       "best_iou_top5": float(ious[best]), "top1_iou": float(ious[0])})
            geom_rows.append(gg)
    G = pd.DataFrame(geom_rows)
    save_csv(OUT / "top5_geometry.csv", G)

    # ---------- failure classification ----------
    oracle_map = dict(zip(O["image_id"], O["oracle_iou"]))
    fail_rows = []
    for m, g in G.groupby("method"):
        best = g.groupby("image_id")["best_iou_top5"].max()
        for iid, b in best.items():
            fail_rows.append({"method": m, "image_id": iid, "best_iou_top5": float(b),
                              "oracle_iou": float(oracle_map.get(iid, np.nan)),
                              "failure_class": failure_class(float(b), float(oracle_map.get(iid, 0)))})
    F = pd.DataFrame(fail_rows)
    save_csv(OUT / "failure_classification.csv", F)
    fail_summary = (F.groupby(["method", "failure_class"]).size()
                    .unstack(fill_value=0).reset_index())
    save_csv(OUT / "failure_summary.csv", fail_summary)

    geom_summary = (G.groupby("method")[["iou", "centre_offset_rel", "width_ratio",
                                         "height_ratio", "aspect_error", "covers_gt_centre"]]
                    .mean().round(4).reset_index())
    save_csv(OUT / "geometry_summary.csv", geom_summary)

    summary = {"oracle": oracle_stats, "geometry": geom_summary.to_dict("records"),
               "failure": fail_summary.to_dict("records"),
               "n_top5_rows": int(len(G))}
    save_json(OUT / "summary.json", summary)

    # ---------- figures ----------
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5))
    axes[0].hist(O["oracle_iou"], bins=25, color="#1f77b4", alpha=0.85)
    axes[0].axvline(0.5, color="k", ls=":", lw=1)
    axes[0].set_xlabel("Oracle IoU (best candidate)")
    axes[0].set_ylabel("images")
    axes[0].set_title("(a) all-candidate Oracle, 150 positive images")
    for m, g in G.groupby("method"):
        axes[1].hist(g["best_iou_top5"], bins=20, alpha=0.55, label=m)
    axes[1].axvline(0.5, color="k", ls=":", lw=1)
    axes[1].set_xlabel("Best IoU in Top-5")
    axes[1].set_title("(b) Top-5 quality")
    axes[1].legend(fontsize=6)
    if len(fail_summary):
        classes = [c for c in ["hit", "A_geometry", "B_ranking", "C_coverage"]
                   if c in fail_summary.columns]
        bottom = np.zeros(len(fail_summary))
        for c in classes:
            axes[2].bar(fail_summary["method"], fail_summary[c], bottom=bottom, label=c)
            bottom += fail_summary[c].to_numpy()
        axes[2].set_ylabel("images")
        axes[2].set_title("(c) failure class")
        axes[2].legend(fontsize=6)
    fig.tight_layout()
    save(fig, p["out_figures"] / "F1_oracle_and_failure.png")

    gate = "B" if "B_ranking" in F["failure_class"].value_counts() and \
        F["failure_class"].value_counts().get("B_ranking", 0) >= F["failure_class"].value_counts().get("A_geometry", 0) \
        else "A"
    summary["gate1_priority"] = gate
    save_json(OUT / "summary.json", summary)

    write_report(summary, O, F, fail_summary, geom_summary, p, gate)
    log.info("oracle mean %.4f, frac>=.5 %.3f, gate1=%s",
             oracle_stats["mean_oracle_iou"], oracle_stats["frac_oracle_ge_0.5"], gate)
    print("PHASE1_OK")


def write_report(summary, O, F, fail_summary, geom_summary, p, gate) -> None:
    o = summary["oracle"]
    L = [
        "# Phase 1 — 候选几何 Oracle 与 Top-K 误差诊断", "",
        "固定候选集 81,352 个（每图 224–230 个，尺度 small/medium/large）。"
        "Oracle 是**固定候选集内每图可达的最大 IoU**，不是 Recall 上限，也不参与任何筛选。", "",
        "## 1. 全候选 Oracle（150 张正图）", "",
        md_table([
            ["平均 Oracle IoU", fmt(o["mean_oracle_iou"])],
            ["中位 Oracle IoU", fmt(o["median_oracle_iou"])],
            ["Oracle ≥ 0.3 的图像比例", fmt(o["frac_oracle_ge_0.3"])],
            ["Oracle ≥ 0.5 的图像比例", fmt(o["frac_oracle_ge_0.5"])],
            ["Oracle ≥ 0.75 的图像比例", fmt(o["frac_oracle_ge_0.75"])],
        ], ["指标", "值"]), "",
        "## 2. Top-5 几何误差", "",
        md_table([[r["method"], fmt(r["iou"]), fmt(r["centre_offset_rel"]),
                   fmt(r["width_ratio"]), fmt(r["height_ratio"]),
                   fmt(r["aspect_error"]), fmt(r["covers_gt_centre"])]
                  for r in summary["geometry"]],
                 ["方法", "Best IoU", "中心偏移/框对角", "宽比", "高比", "长宽比误差", "覆盖 GT 中心"]), "",
        "## 3. 失败类型", "",
        "定义：hit = Best IoU@5 ≥ 0.5；B_ranking = 未命中但 Oracle ≥ 0.5（正确候选存在，排序失败）；"
        "A_geometry = 未命中且 0.3 ≤ Oracle < 0.5（候选位置大致正确但几何偏差）；"
        "C_coverage = Oracle < 0.3（候选集未覆盖目标）。", "",
        md_table([[r["method"], *[r.get(c, 0) for c in ["hit", "A_geometry", "B_ranking", "C_coverage"]]]
                  for r in summary["failure"]],
                 ["方法", "hit", "A_geometry", "B_ranking", "C_coverage"]), "",
        "## 4. Gate 1", "",
        f"失败类型以 **{gate}** 为主。"
        + (" 正确候选已经存在，主要问题是排序——优先研究候选相关视觉差分与文本差分。"
           if gate == "B" else
           " 候选几何误差占比不可忽略，后续应考虑 XYWH 精化（Phase 6）。"), "",
        "## 5. 产物", "",
        "- `results/phase1/oracle_per_image.csv`、`top5_geometry.csv`、"
        "`failure_classification.csv`、`failure_summary.csv`、`summary.json`；",
        "- `figures/F1_oracle_and_failure.png`。",
    ]
    (p["out_reports"] / "oracle_analysis.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
