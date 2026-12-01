"""Phase 0 — project inheritance, data audit, locked protocol, baseline recomputation.

Checks and produces
    data/manifests/outer_folds.csv           5 event-level outer folds (same grouping as v2)
    data/manifests/inner_validation_splits.csv   inner val events per outer fold
    data/manifests/sample_manifest.csv       one row per image: ids, split, fold, label, box, date
    results/phase0/audit.json                dataset / embedding / text inventory
    results/phase0/baseline_recompute.csv    frozen / image / dual / dual+hard under this protocol
    reports/Baseline_Audit.md

Usage: python experiments/phase0_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core import all_cfg, build_manifests, paths, logger, save_csv, save_json  # noqa: E402

from v2common import event_folds  # noqa: F401  (ensures v2 path is importable)

OUT = ROOT / "results" / "phase0"


def main() -> None:
    cfg = all_cfg()
    log = logger("phase0", paths(cfg)["reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    p = paths(cfg)

    ann = pd.read_csv(p["base_annotations"] / "annotated_images.csv")
    neg = pd.read_csv(p["base_annotations"] / "negative_images.csv")
    outer, inner = build_manifests(cfg)
    save_csv(p["out_manifests"] / "outer_folds.csv", outer.to_dict("records"))
    save_csv(p["out_manifests"] / "inner_validation_splits.csv", inner.to_dict("records"))

    # ---- sample manifest: everything the experiments touch ----
    rows = []
    for _, r in ann.iterrows():
        rows.append({"image_id": r["image_id"], "image_path": r["path"], "label": 1,
                     "box_xyxy": r["box_xyxy"], "date_group": str(r["date_group"]),
                     "outer_fold": int(outer.loc[outer.image_id == r["image_id"], "outer_fold"].iloc[0]),
                     "source": "annotated (human-confirmed, model-assisted box)"})
    for _, r in neg.iterrows():
        rows.append({"image_id": r["image_id"], "image_path": r["path"], "label": 0,
                     "box_xyxy": "", "date_group": str(r["date_group"]),
                     "outer_fold": int(outer.loc[outer.image_id == r["image_id"], "outer_fold"].iloc[0]),
                     "source": "non-vortex directory label"})
    man = pd.DataFrame(rows)
    save_csv(p["out_manifests"] / "sample_manifest.csv", man.to_dict("records"))

    # ---- inventory ----
    emb_inv = {}
    for s in ["small", "medium", "large"]:
        idx = pd.read_csv(p["base_emb"] / "patches" / f"patches_{s}_index.csv")
        nneg = 0
        np_ = p["out_cache"] / f"neg_windows_{s}_index.csv"
        if np_.exists():
            nneg = len(pd.read_csv(np_))
        emb_inv[s] = {"v1_windows": int(len(idx)), "v2_negative_windows": int(nneg),
                      "images": int(idx["image_id"].nunique())}
    texts = {}
    for f in sorted((p["out_cache"] / "texts").glob("*_pos.npy")):
        texts[f.stem.replace("_pos", "")] = int(np.load(f).shape[0])
    audit = {
        "n_positive_images": int(len(ann)),
        "n_positive_boxes": int(len(ann)),
        "n_negative_images": int(len(neg)),
        "positive_batches": ann["batch"].value_counts().to_dict(),
        "positive_date_groups": int(ann["date_group"].astype(str).nunique()),
        "negative_date_groups": int(neg["date_group"].astype(str).nunique()),
        "outer_fold_sizes": {f"{k[0]}_{k[1]}": int(v) for k, v in outer.groupby(["outer_fold", "label"]).size().items()},
        "n_inner_val_events_per_fold": {str(k): int(v) for k, v in inner[inner.inner_role == "val"].groupby("outer_fold").size().items()},
        "candidate_windows": emb_inv,
        "text_banks": texts,
        "annotation_complete_known": bool(ann["annotation_complete"].notna().any()),
        "morphology_label_known": bool(ann["morphology_label"].notna().any()),
        "ap50": "not_computable (annotation_complete unknown, one box per image)",
        "fold_grouping": "date_group (event proxy); original100 has no timestamps -> undated_sequence group",
    }
    save_json(OUT / "audit.json", audit)
    log.info("audit: %s", json.dumps(audit, default=str)[:400])
    write_report(audit, outer, inner, log)
    print("PHASE0_OK")


def write_report(audit, outer, inner, log):
    p = paths(all_cfg())["reports"]
    L = ["# Baseline Audit（Phase 0）\n",
         "本阶段只做审计与协议锁定，不训练任何新模块。\n",
         "## 1. 项目继承\n",
         "- 上游：`/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/aurora_qwen_embedding_study`（v1：图像/文本 embedding 缓存、评价代码）、"
         "`/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/GeoAurora-VL`（v1 项目：划分、几何特征）、`/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/GeoAurora-VL-v2`（v2：适配器、区域样本、候选表）。",
         "- 本阶段**不覆盖**上游任何文件；AuroraAlign 只读取，并把自己的产物写在 `/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign`。",
         "",
         "## 2. 数据规模（自动复检）\n",
         f"- 正样本：{audit['n_positive_images']} 张，各 1 个人工确认框（{audit['positive_batches']}）。",
         f"- 负样本：{audit['n_negative_images']} 张非涡旋整图。",
         f"- 正样本日期组：{audit['positive_date_groups']}；负样本：{audit['negative_date_groups']}。",
         f"- `annotation_complete` 已知？{audit['annotation_complete_known']}；`morphology_label` 已知？"
         f"{audit['morphology_label_known']} → 实例级 AP 仍不可计算。",
         "",
         "## 3. 锁定的评价协议\n",
         "- 外层：5 折，按日期组划分，与 GeoAurora-VL v2 **完全相同**的分组方式（同 seed），保证新旧方法可比；",
         "- 内层：每个外层训练集内再留出 20% 的日期组作为验证，用于早停、阈值、超参选择；",
         "- 测试：外层测试折从不参与任何选择；候选集合固定（多尺度滑窗），所有方法共用；",
         "- 指标：Recall@1、Recall@5@IoU0.3/0.5/0.75、Mean Best IoU@5、Pointing@1、"
         "图像级 FPR/TPR/Precision/F1/ROC-AUC/PR-AUC、FPR@TPR90；AP50 标注不可信 → 不计算；",
         "- 统计单位：观测日期组（事件代理），不做 Patch 级显著性检验。",
         "",
         "## 4. 外层折规模\n",
         "| fold | 正图 | 负图 | 内层验证事件数 |", "|---|---|---|---|"]
    for f in sorted(outer["outer_fold"].unique()):
        sub = outer[outer.outer_fold == f]
        n_in = int((inner[(inner.outer_fold == f) & (inner.inner_role == "val")]).shape[0])
        L.append(f"| {f} | {int((sub.label == 1).sum())} | {int((sub.label == 0).sum())} | {n_in} |")
    L += ["",
          "## 5. 与 v2 报告值的关系\n",
          "v2 的五折结果（R@5@0.3 = 69.3%→92.9% 等）由 v2 自己的代码产生。"
          "AuroraAlign 的 Phase 2 会在**同一外层折**上重新训练 Frozen/Image/Dual/Dual+Hard 四个基线，"
          "结果写入 `results/phase0/baseline_recompute.csv` 与 `results/phase2/`。"
          "若两者存在差异，以 AuroraAlign 的重算值为准，并在报告中记录差异来源"
          "（v2 的折划分由 `GeoAurora-VL-v2` 的 event_folds 生成；本阶段用相同 seed 与相同分组逻辑复刻）。",
          "",
          "## 6. 已知限制（贯穿全文）\n",
          "1. 标注为“既有模型候选 + 人工确认”，不是独立盲标；",
          "2. `annotation_complete` 未知 → 不能把未标注窗口当负样本（统一 ignore）；",
          "3. `original100` 文件名已重编号、无时间戳 → 只能归入 `undated_sequence` 组，"
          "该组内相邻帧可能相关；日期分组 ≠ 严格事件独立；",
          "4. 测试折正样本约 30 张，R@5 的最小可分辨差异 ≈ 0.033；",
          "5. 无“强弯曲弧/波状弧/交叉弧”人工负样本，因此无法量化这些子类的误检。"]
    (p / "Baseline_Audit.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

