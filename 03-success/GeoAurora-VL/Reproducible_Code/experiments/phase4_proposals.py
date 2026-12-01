"""Phase 5 — proposal generation and coverage analysis (GGPG).

Compares three proposal families on the same 150 annotated images:
    A  fixed sliding windows (64/110/176, previous study)
    B  geometry-guided proposals (this work)
    C  hybrid (A union B, de-duplicated)

Coverage metrics (no scoring involved):
    OracleIoU over the whole set (coverage ceiling)
    ProposalRecall@K for K in {20, 50, 100}, random K-subsampling averaged over draws
    (this isolates coverage from ranking quality)
Plus: proposals/image, mean area, generation time.

Outputs
    results/phase4_proposals/proposals_geometry.csv
    results/phase4_proposals/coverage.csv
    results/phase4_proposals/summary.csv
    reports/Proposal_Refinement_Report.md   (coverage part; refinement appended later)

Usage: python experiments/phase4_proposals.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import box_iou, load_config, load_gray, save_csv, setup_logging  # noqa: E402
from proposals.geometry_proposals import geometry_proposals_for_image  # noqa: E402
from proposals.sliding_windows import sliding_windows  # noqa: E402

OUT = ROOT / "results" / "phase4_proposals"
BUDGETS = [20, 50, 100]
IOU_THRS = [0.3, 0.5, 0.75]
DRAWS = 20


def fixed_proposals(w: int, h: int, scales: dict) -> list[tuple[float, float, float, float]]:
    out = []
    for name, spec in scales.items():
        out += sliding_windows(w, h, int(spec["patch"]), int(spec["stride"]))
    return out


def coverage_metrics(boxes, gt_box, rng, draws=DRAWS) -> dict:
    if not boxes:
        return {"oracle_iou": 0.0, **{f"recall@{k}": 0.0 for k in BUDGETS},
                **{f"recall@{k}_iou{t}": 0.0 for k in BUDGETS for t in IOU_THRS}}
    ious = np.array([box_iou(b, gt_box) for b in boxes])
    out = {"oracle_iou": float(ious.max())}
    for k in BUDGETS:
        if len(boxes) <= k:
            sub = ious
            out[f"recall@{k}"] = float((sub >= 0.3).any())
        else:
            vals = []
            for _ in range(draws):
                idx = rng.choice(len(boxes), size=k, replace=False)
                vals.append(float((ious[idx] >= 0.3).any()))
            out[f"recall@{k}"] = float(np.mean(vals))
        for t in IOU_THRS:
            if len(boxes) <= k:
                out[f"recall@{k}_iou{t}"] = float((ious >= t).any())
            else:
                vals = [float((ious[rng.choice(len(boxes), size=k, replace=False)] >= t).any())
                        for _ in range(draws)]
                out[f"recall@{k}_iou{t}"] = float(np.mean(vals))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config("baseline.yaml")
    cfg["geometry"] = load_config("geometry.yaml")
    log = setup_logging("phase4_proposals", cfg["paths"]["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)

    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    neg = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")
    split = pd.read_csv(Path(cfg["paths"]["out_data"]) / "splits" / "data_split.csv")
    smap = dict(zip(split["image_id"], split["split"]))
    pos_imgs = list(ann["image_id"])
    neg_imgs = list(neg["image_id"])[:60]      # same 60 negatives the patch study scored
    all_imgs = pos_imgs + neg_imgs
    paths = dict(zip(ann["image_id"], ann["path"]))
    paths.update(dict(zip(neg["image_id"], neg["path"])))
    if args.limit:
        all_imgs = all_imgs[: args.limit]

    rng = np.random.default_rng(cfg["project"]["seed"])
    rows, cov_rows = [], []
    t0 = time.perf_counter()
    for n, image_id in enumerate(all_imgs, start=1):
        g = load_gray(paths[image_id])
        h, w = g.shape
        props = geometry_proposals_for_image(g, cfg)
        fixed = fixed_proposals(w, h, cfg["proposals"]["scales"])
        for i, p in enumerate(props):
            rows.append(p.as_row(image_id, i) | {"split": smap.get(image_id, "unassigned")})
        gt = None
        if image_id in ann["image_id"].values:
            gt = json.loads(ann.loc[ann.image_id == image_id, "box_xyxy"].iloc[0])
        if gt is not None:
            sets = {
                "A_fixed": fixed,
                "B_geometry": [p.box for p in props],
                "C_hybrid": fixed + [p.box for p in props],
            }
            for name, boxes in sets.items():
                m = coverage_metrics(boxes, gt, rng)
                cov_rows.append({"image_id": image_id, "split": smap.get(image_id, ""),
                                 "proposal_set": name, "n_proposals": len(boxes), **m})
        if n % 25 == 0:
            log.info("%d/%d images, %.2f s/image", n, len(all_imgs), (time.perf_counter() - t0) / n)
    elapsed = time.perf_counter() - t0
    save_csv(OUT / "proposals_geometry.csv", rows)
    cov = pd.DataFrame(cov_rows)
    save_csv(OUT / "coverage.csv", cov.to_dict("records"))

    summ = []
    for name, g in cov.groupby("proposal_set"):
        d = {"proposal_set": name, "n_images": len(g), "n_proposals_mean": round(float(g["n_proposals"].mean()), 1),
             "oracle_iou_mean": round(float(g["oracle_iou"].mean()), 4),
             "oracle_iou_median": round(float(g["oracle_iou"].median()), 4),
             "oracle_iou_max": round(float(g["oracle_iou"].max()), 4)}
        for k in BUDGETS:
            for t in IOU_THRS:
                d[f"recall@{k}_iou{t}"] = round(float(g[f"recall@{k}_iou{t}"].mean()), 4)
        # oracle coverage rate: fraction of images with ANY proposal at IoU>=t
        for t in IOU_THRS:
            d[f"any_iou>={t}"] = round(float((g["oracle_iou"] >= t).mean()), 4)
        summ.append(d)
    summ_df = pd.DataFrame(summ)
    save_csv(OUT / "summary.csv", summ_df.to_dict("records"))
    if "A_fixed" in set(cov["proposal_set"]):
        n_fixed = float(cov[cov.proposal_set == "A_fixed"]["n_proposals"].mean())
        n_geo = float(cov[cov.proposal_set == "B_geometry"]["n_proposals"].mean())
        summ_df["proposals_per_image"] = summ_df["proposal_set"].map(
            {"A_fixed": n_fixed, "B_geometry": n_geo, "C_hybrid": n_fixed + n_geo})
    save_csv(OUT / "summary.csv", summ_df.to_dict("records"))
    meta = {"images": len(all_imgs), "seconds_total": round(elapsed, 1),
            "seconds_per_image": round(elapsed / max(len(all_imgs), 1), 3),
            "proposals_total": len(rows),
            "proposals_per_image": round(len(rows) / max(len(all_imgs), 1), 1)}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("proposals: %s", meta)
    write_report(cfg, summ_df, meta, log)
    print("PHASE4_OK")


def write_report(cfg, summ_df, meta, log):
    rep = Path(cfg["paths"]["out_reports"])
    L = ["# Proposal & Refinement Report（候选生成与边界修正）\n",
         "## 1. 候选生成\n",
         f"- 生成 {meta['proposals_total']} 个几何候选，覆盖 {meta['images']} 张图像，"
         f"平均 {meta['proposals_per_image']:.1f} 个/图，{meta['seconds_per_image']:.2f} s/图。",
         "- 几何候选完全不使用真实框：由背景抑制 → Frangi 弧结构 → 骨架 → 卷绕响应网格 → "
         "卷绕中心局部极大 → 骨架局部外接框 + 2 档扩展得到。",
         "- 固定滑窗候选沿用上一阶段（64/110/176，stride 为尺寸一半，含边界覆盖）。\n",
         "## 2. 候选覆盖能力（仅诊断，不参与预测筛选）\n",
         "| 候选集 | 每图候选数 | Oracle IoU 均值 | 中位数 | IoU≥0.3 比例 | IoU≥0.5 比例 | IoU≥0.75 比例 |",
         "|---|---|---|---|---|---|---|"]
    for _, r in summ_df.sort_values("proposal_set").iterrows():
        L.append(f"| {r['proposal_set']} | {r['n_proposals_mean']:.0f} | {r['oracle_iou_mean']:.3f} | "
                 f"{r['oracle_iou_median']:.3f} | {r['any_iou>=0.3']:.3f} | {r['any_iou>=0.5']:.3f} | "
                 f"{r['any_iou>=0.75']:.3f} |")
    L.append("\n### 固定候选预算下的召回（随机抽取 K 个候选，20 次平均）\n")
    L.append("| 候选集 | R@20 (IoU.5) | R@50 (IoU.5) | R@100 (IoU.5) | R@20 (IoU.75) | R@50 (IoU.75) | R@100 (IoU.75) |")
    L.append("|---|---|---|---|---|---|---|")
    for _, r in summ_df.sort_values("proposal_set").iterrows():
        L.append(f"| {r['proposal_set']} | {r['recall@20_iou0.5']} | {r['recall@50_iou0.5']} | "
                 f"{r['recall@100_iou0.5']} | {r['recall@20_iou0.75']} | {r['recall@50_iou0.75']} | "
                 f"{r['recall@100_iou0.75']} |")
    L.append("\n说明：固定滑窗本身没有可比的分值，因此预算内召回用**随机子采样**估计，"
             "这样比较的是“候选集合的覆盖能力”，而不是“打分排序能力”。"
             "打分排序的效果在 Fusion / End-to-End 部分单独报告。\n")
    L.append("## 3. 解读\n")
    a = summ_df[summ_df.proposal_set == "A_fixed"]
    b = summ_df[summ_df.proposal_set == "B_geometry"]
    if not (a.empty or b.empty):
        L.append(f"- 固定滑窗每图 {a['n_proposals_mean'].iloc[0]:.0f} 个候选的 Oracle IoU 为 "
                 f"{a['oracle_iou_mean'].iloc[0]:.3f}，几何候选（{b['n_proposals_mean'].iloc[0]:.0f} 个/图）为 "
                 f"{b['oracle_iou_mean'].iloc[0]:.3f}。")
        diff = float(b["oracle_iou_mean"].iloc[0] - a["oracle_iou_mean"].iloc[0])
        if diff > 0.02:
            L.append(f"- 几何候选把覆盖上限提高了 {diff:+.3f}，说明“围绕卷绕结构生成框”确实能覆盖到固定网格"
                     "难以对齐的目标范围。")
        elif diff < -0.02:
            L.append(f"- 几何候选的覆盖上限反而低 {diff:+.3f}，说明卷绕响应的定位还不够稳定，"
                     "或候选框没有覆盖目标的主要范围。这是必须如实报告的负面结果。")
        else:
            L.append("- 两类候选的覆盖上限接近，几何候选的价值可能主要体现在候选数量更少、"
                     "以及后续打分的可解释性上，而不是覆盖能力。")
    L.append("\n**限制**：IoU≥0.5 的比例仍然偏低，说明“极小外接框”与人工框的定义不完全一致；"
             "本报告不把 Oracle IoU 当作定位性能，只作为候选上限的诊断。")
    (rep / "Proposal_Refinement_Report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
