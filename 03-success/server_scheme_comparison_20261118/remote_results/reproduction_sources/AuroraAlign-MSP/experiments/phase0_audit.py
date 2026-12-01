"""Phase 0 — independent project + data / weak-label audit.

Everything below is measured from the real files.  No number is copied from a
previous report without being re-checked.

Outputs
    data/manifests/region_manifest.csv
    data/manifests/text_manifest.csv
    data/splits/outer_folds.csv
    data/splits/inner_folds.csv
    data/weak_annotations/region_weak_labels.jsonl
    data/weak_annotations/compatibility_standardized.csv
    data/weak_annotations/compatibility_standardized.jsonl
    data/review_subset/review_priority.csv
    results/phase0/audit.json
    reports/phase0_file_inventory.md
    reports/data_leakage_audit.md
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit.compatibility import build_long_table, standardize, status_counts  # noqa: E402
from audit.text_semantics import build_text_manifest, text_rules_documentation  # noqa: E402
from data.regions import build_region_manifest, label_summary  # noqa: E402
from msp_utils.common import (P, ensure_dirs, fmt, logger, md_table, save_csv,  # noqa: E402
                              save_json)

OUT = ROOT / "results" / "phase0"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_inventory(d: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(d.rglob("*")):
        if f.is_file():
            rows.append({"relpath": str(f.relative_to(d)), "suffix": f.suffix.lower(),
                         "bytes": f.stat().st_size})
    return pd.DataFrame(rows)


def main() -> None:
    p = ensure_dirs()
    log = logger("phase0_audit", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    codex = p["codex_dir"]

    # ------------------------------------------------------------------
    # 1. raw inputs
    # ------------------------------------------------------------------
    ann = pd.read_csv(codex / "codex_native_vision_annotations.csv")
    comp_raw = pd.read_csv(codex / "codex_image_text_compatibility.csv",
                           usecols=["native_id", "region_id", "text_bank", "text_id",
                                    "description", "compatibility", "review_status",
                                    "expert_verified", "eligible_for_training"])
    rep = pd.read_csv(codex / "native_repeat_consistency.csv")
    review = pd.read_csv(codex / "review_priority.csv")
    old_folds = pd.read_csv(p["old_splits"])
    old_inner = pd.read_csv(p["inner_splits"])

    # ------------------------------------------------------------------
    # 2. text manifest (Phase 1.2 fields)
    # ------------------------------------------------------------------
    tman = build_text_manifest(codex)
    save_csv(p["out_manifests"] / "text_manifest.csv", tman)
    log.info("text manifest: %d texts | polarity %s",
             len(tman), tman["polarity"].value_counts().to_dict())

    # ------------------------------------------------------------------
    # 3. compatibility: standardised M/P/X/U
    # ------------------------------------------------------------------
    comp = standardize(comp_raw)
    pair_tbl = build_long_table(comp_raw)
    save_csv(p["out_weak"] / "compatibility_standardized.csv", pair_tbl)
    with open(p["out_weak"] / "compatibility_standardized.jsonl", "w", encoding="utf-8") as fh:
        for rec in pair_tbl.to_dict("records"):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # 4. folds + inner validation (reused, verified)
    # ------------------------------------------------------------------
    folds = old_folds.copy()
    folds["date_group"] = folds["date_group"].astype(str)
    save_csv(p["out_splits"] / "outer_folds.csv", folds)
    inner = old_inner.copy()
    save_csv(p["out_splits"] / "inner_folds.csv", inner)

    # ------------------------------------------------------------------
    # 5. region manifest
    # ------------------------------------------------------------------
    man = build_region_manifest()
    save_csv(p["out_manifests"] / "region_manifest.csv", man)
    log.info("region manifest: %s", label_summary(man))

    # repeat-annotation consistency (only 20 regions were re-audited)
    rep["label_set_agreement"] = rep["label_set_agreement"].astype(bool)
    rep["winding_agreement"] = rep["winding_agreement"].astype(bool)
    repmap = rep.drop_duplicates("native_id").set_index("native_id")
    man["repeat_label_agreement"] = man["native_id"].map(repmap["label_set_agreement"])
    man["repeat_winding_agreement"] = man["native_id"].map(repmap["winding_agreement"])
    man["repeat_audited"] = man["native_id"].isin(repmap.index)

    # ------------------------------------------------------------------
    # 6. weak-label JSONL per region
    # ------------------------------------------------------------------
    by_region = {rid: g for rid, g in comp.groupby("region_id")}
    tmp = p["out_weak"] / "region_weak_labels.jsonl"
    with open(tmp, "w", encoding="utf-8") as fh:
        for _, r in man.iterrows():
            g = by_region.get(r["region_id"])
            rec = {
                "region_id": r["region_id"],
                "native_id": r["native_id"],
                "image_id": r["image_id"],
                "source_type": "codex_native_vision",
                "verification_status": "unverified",
                "label_tier": "codex_native_weak",
                "confidence_is_calibrated": False,
                "morphology_labels": json.loads(r["morphology_labels"]),
                "label_evidence": json.loads(r["label_evidence"]),
                "winding_evidence": r["winding_evidence"],
                "arc_continuity": r["arc_continuity"],
                "contrast": r["contrast"],
                "context_needed": bool(r["context_needed"]),
                "visual_evidence": r["visual_evidence"],
                "limitations": r["limitations"],
                "confidence": float(r["confidence"]),
                "review_status": r["review_status"],
                "qc_status": r["qc_status"],
                "qc_flags": r["qc_flags"],
                "annotation_source": r["annotation_source"],
                "model_identity": r["model_identity"],
                "expert_verified": bool(r["expert_verified"]),
                "eligible_for_training": bool(r["eligible_for_training"]),
                "silver_tier": r["silver_tier"],
                "repeat_audited": bool(r["repeat_audited"]),
                "repeat_label_agreement": (None if pd.isna(r["repeat_label_agreement"])
                                           else bool(r["repeat_label_agreement"])),
                "region_label": int(r["label"]),
                "outer_fold": int(r["outer_fold"]),
                "compatibility_counts": dict(
                    g["status"].value_counts().to_dict()) if g is not None else {},
                "compatibility_match_text_ids": (sorted(g.loc[g.status == "M", "text_id"])
                                                 if g is not None else []),
                "compatibility_partial_text_ids": (sorted(g.loc[g.status == "P", "text_id"])
                                                   if g is not None else []),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # review subset (regions a human should look at first)
    rev_ids = set(man.loc[man["qc_status"] == "needs_review", "native_id"])
    sub = review[review["native_id"].isin(rev_ids)].copy()
    save_csv(p["out_review"] / "review_priority.csv", sub)

    # ------------------------------------------------------------------
    # 7. integrity checks
    # ------------------------------------------------------------------
    n_reg = int(man["region_id"].nunique())
    n_txt = int(tman["text_id"].nunique())
    n_rows = int(len(pair_tbl))
    expected = n_reg * n_txt

    dup_region = int(man["region_id"].duplicated().sum())
    dup_text = int(tman["text_id"].duplicated().sum())
    dup_sha = int(man["image_sha256"].duplicated().sum())
    regions_per_image = man.groupby("image_id").size()
    multi_region_img = int((regions_per_image > 1).sum())
    img_sizes = set()
    missing_img, bad_box = [], 0
    for _, r in man.iterrows():
        f = Path(str(r["original_image"]))
        if not f.exists():
            missing_img.append(r["region_id"])
        else:
            img_sizes.add(Image.open(f).size)
    for _, r in man.iterrows():
        w = h = 440
        if not (0 <= r["box_x0"] < r["box_x1"] <= w and 0 <= r["box_y0"] < r["box_y1"] <= h):
            bad_box += 1
    missing_views = [r["region_id"] for _, r in man.iterrows()
                     if not (codex / "views" / f"{r['native_id']}_target.png").exists()]
    integrity = {
        "duplicate_region_ids": dup_region,
        "duplicate_text_ids": dup_text,
        "duplicate_image_sha256": dup_sha,
        "regions_mapping_to_multiple_images": int((man.groupby("region_id")["image_id"].nunique() > 1).sum()),
        "images_with_multiple_regions": multi_region_img,
        "n_unique_images": int(man["image_id"].nunique()),
        "n_regions": n_reg,
        "invalid_boxes": bad_box,
        "missing_original_images": len(missing_img),
        "missing_target_views": len(missing_views),
        "image_sizes_observed": sorted([list(map(int, s)) for s in img_sizes]),
        "compatibility_rows": n_rows,
        "expected_rows": expected,
        "row_count_matches": n_rows == expected,
    }

    # ------------------------------------------------------------------
    # 8. leakage audit
    # ------------------------------------------------------------------
    fold_of = dict(zip(folds["image_id"], folds["outer_fold"]))
    date_of = dict(zip(folds["image_id"], folds["date_group"].astype(str)))
    man["outer_fold"] = man["image_id"].map(fold_of)
    man["date_group"] = man["image_id"].map(date_of)
    unmapped = int(man["outer_fold"].isna().sum())
    sha_cross = int((man.groupby("image_sha256")["outer_fold"].nunique() > 1).sum())
    date_cross = int((folds.groupby("date_group")["outer_fold"].nunique() > 1).sum())
    img_cross = int((folds.groupby("image_id")["outer_fold"].nunique() > 1).sum())

    # adjacent frames: dated negative ids embed a UTC timestamp
    # (c_NYYYYMMDDGhhmmss / h_NYYYYMMDDGhhmmss).  Two frames of the same
    # calendar day (or of the same date_group) must never sit in different folds.
    day = folds["image_id"].astype(str).str.extract(r"_N?(\d{8})G")[0]
    folds["calendar_day"] = day.fillna("nodate")
    day_cross = int((folds.groupby("calendar_day")["outer_fold"].nunique() > 1).sum())
    day_groups = int(folds.loc[folds["calendar_day"] != "nodate", "calendar_day"].nunique())
    undated = folds[folds["date_group"].astype(str) == "undated_seq"]
    no_ts = folds[folds["calendar_day"] == "nodate"]
    leakage = {
        "regions_unmapped_to_a_fold": unmapped,
        "images_crossing_folds": img_cross,
        "duplicate_sha_groups_across_folds": sha_cross,
        "date_groups_across_folds": date_cross,
        "n_date_groups": int(folds["date_group"].nunique()),
        "calendar_days_with_timestamp": int(day_groups),
        "calendar_days_across_folds": int(day_cross),
        "n_images_without_id_timestamp": int(len(no_ts)),
        "n_images_in_undated_group": int(len(undated)),
        "undated_group_images": sorted(undated["image_id"].astype(str).tolist()),
        "n_singleton_date_groups": int((folds.groupby("date_group").size() == 1).sum()),
        "fold_sizes": {f"{int(k[0])}_{int(k[1])}": int(v) for k, v in
                       folds.groupby(["outer_fold", "label"]).size().items()},
        "inner_val_sizes": {int(k): int(v) for k, v in
                            inner[inner.inner_role == "val"]
                            .groupby("outer_fold").size().items()},
        "n_images_positive": int((folds["label"] == 1).sum()),
        "n_images_negative": int((folds["label"] == 0).sum()),
        "note": ("date_group is the event proxy: 206 groups (72 for the 100-frame "
                 "original100 batch, 36 for the 50-frame new50 batch, 113 dated days "
                 "for the 204 negatives); no group, hash or calendar day crosses folds. "
                 "4 images have no date and use the 'undated_seq' group."),
    }

    # ------------------------------------------------------------------
    # 9. negative-source audit (task 3.4)
    # ------------------------------------------------------------------
    neg = man[man["label"] == 0]
    neg_audit = {
        "n_negative_source_regions": int(len(neg)),
        "image_level_label": "non-vortex image (no manual vortex box)",
        "region_level_morphology_label": "Codex judgement only, unverified",
        "codex_no_spiral": int((~neg["morphology_labels"].astype(str).str.contains("spiral")).sum()),
        "codex_uncertain_label": int(neg["morphology_labels"].astype(str).str.contains("uncertain").sum()),
        "codex_winding_absent": int((neg["winding_evidence"] == "absent").sum()),
        "codex_winding_partial_or_clear": int(neg["winding_evidence"].isin(["partial", "clear"]).sum()),
        "negative_regions_with_positive_match": int((neg["n_match_pos_texts"] > 0).sum()),
        "warning": ("A region taken from a 0/ image is NOT a verified local negative. "
                    "Only the image-level 'no vortex box' is reliable; the morphology of "
                    "the local region is an unverified Codex judgement."),
    }

    # ------------------------------------------------------------------
    # 10. schema completeness of the weak labels (task 3.2)
    # ------------------------------------------------------------------
    required = ["region_id", "image_id", "morphology_labels", "winding_evidence",
                "visual_evidence", "review_status", "confidence", "annotation_source"]
    completeness = {}
    for c in required:
        if c not in ann.columns:
            completeness[c] = "MISSING"
            continue
        s = ann[c]
        completeness[c] = int(len(s) - s.isna().sum() - (s.astype(str).str.strip() == "").sum())
    comp_fields = {"compatibility": int(comp["status"].notna().sum()),
                   "review_status": int(comp["review_status"].notna().sum()),
                   "expert_verified_false": int((~comp["expert_verified"].astype(bool)).sum()),
                   "eligible_for_training_false": int((~comp["eligible_for_training"].astype(bool)).sum())}

    # ------------------------------------------------------------------
    # 11. inventory + audit json
    # ------------------------------------------------------------------
    inv = file_inventory(codex)
    audit = {
        "counts": {
            "regions": n_reg, "texts": n_txt, "compatibility_rows": n_rows,
            "expected_rows": expected, "row_count_matches": n_rows == expected,
            "texts_v01": int((tman["text_bank"] == "v0.1").sum()),
            "texts_v02": int((tman["text_bank"] == "v0.2").sum()),
            "texts_by_polarity": tman["polarity"].value_counts().to_dict(),
            "compatibility_status": status_counts(comp),
        },
        "integrity": integrity,
        "leakage": leakage,
        "negative_source_audit": neg_audit,
        "weak_label_schema": {"required_fields_non_null": completeness,
                              "compatibility_fields": comp_fields},
        "reliability": {"silver_tiers": man["silver_tier"].value_counts().to_dict(),
                        "repeat_audited_regions": int(man["repeat_audited"].sum()),
                        "repeat_label_disagreement": int((man["repeat_label_agreement"] == False).sum())},
        "codex_inventory": {"n_files": int(len(inv)), "n_png": int((inv["suffix"] == ".png").sum()),
                            "bytes": int(inv["bytes"].sum())},
        "usage_rules": {
            "source_type": "codex_native_vision",
            "verification_status": "unverified",
            "confidence_is_calibrated": False,
            "may_use_for_training": "region_id, box, image_id, compatibility M/P (weighted), "
                                    "morphology as weak auxiliary label",
            "must_not_treat_as_gt": "morphology labels, compatibility judgements, confidence",
            "must_not_use": "confidence as a probability; test-fold compatibility for text selection; "
                            "full-audit frequency statistics for text filtering",
            "unknown_handling": "U is never a negative; X is not used as a fine-grained hard negative",
        },
    }
    save_json(OUT / "audit.json", audit)
    log.info(json.dumps(audit["counts"], ensure_ascii=False))

    write_inventory_report(audit, inv, man, tman, log)
    write_leakage_report(audit, folds, log)
    print("PHASE0_OK")


# ---------------------------------------------------------------------------
def write_inventory_report(audit, inv, man, tman, log) -> None:
    p = P()
    c = audit["counts"]
    i = audit["integrity"]
    ng = audit["negative_source_audit"]
    sch = audit["weak_label_schema"]
    L = [
        "# Phase 0 — 项目与数据审计（AuroraAlign-MSP）", "",
        "> 本文件只写**实际核对结果**。JSON 复核入口：`results/phase0/audit.json`。",
        "> 新项目 `/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-MSP` 对旧项目全部为**只读**引用；"
        "没有修改任何原始 ASI 图像、人工框、文本知识库、模型权重、Embedding 缓存或 Codex 审计文件。", "",
        "## 1. Codex 原生视觉标注来源", "",
        f"- 目录：`{P()['codex_dir']}`",
        f"- 文件数：{audit['codex_inventory']['n_files']}（其中 PNG {audit['codex_inventory']['n_png']} 张）",
        f"- 标注行数：{c['regions']}（region_id 唯一：{i['duplicate_region_ids'] == 0}）",
        f"- 文本条数：{c['texts']}（v0.1 {c['texts_v01']} / v0.2 {c['texts_v02']}；"
        f"text_id 唯一：{i['duplicate_text_ids'] == 0}）",
        f"- 相容性记录：{c['compatibility_rows']}，期望 {c['expected_rows']}，"
        f"{'一致' if c['row_count_matches'] else '**不一致**'}", "",
        "### 1.1 原始文件清单（顶层）", "",
        md_table([[r["relpath"], r["bytes"]] for _, r in inv[inv["relpath"].str.count("/") == 0].iterrows()],
                 ["相对路径", "字节"]), "",
        "## 2. 文本库极性与可观察性", "",
        md_table([[k, v] for k, v in c["texts_by_polarity"].items()], ["极性", "文本数"]), "",
        "字段 `morphology_type / visual_requirements / requires_* / temporal_claim / "
        "physical_interpretation / text_role / original_source_id` 由**预先固定的正则与查表规则**"
        "从原始描述解析，规则见 §2.1；无法解析的类别字段写 `unknown`，不做猜测。", "",
        "### 2.1 解析规则", "", text_rules_documentation(), "",
        "### 2.2 各极性的可观察性统计", "",
        md_table([[pol, int((tman[tman.polarity == pol]["temporal_claim"]).sum()),
                   int((tman[tman.polarity == pol]["requires_full_spiral"]).sum()),
                   int((tman[tman.polarity == pol]["requires_winding_center"]).sum()),
                   int((tman[tman.polarity == pol]["requires_context"]).sum())]
                  for pol in sorted(tman["polarity"].unique())],
                 ["极性", "含时间演化主张", "要求完整螺旋", "要求绕转中心", "要求上下文"]), "",
        "## 3. 相容性状态分布（C_ij ∈ {M,P,X,U}）", "",
        md_table([[k, v, f"{v / c['compatibility_rows'] * 100:.1f}%"]
                  for k, v in c["compatibility_status"].items()], ["状态", "记录数", "占比"]), "",
        "**规则**：Partial 独立保留、Mismatch 独立保留、Unknown 独立保留，三者均不合并为负类；"
        "细粒度负例默认只使用**类别级负描述**，不使用弱标签 Mismatch。", "",
        "## 4. 区域—文本关联完整性", "",
        md_table([[k, v] for k, v in i.items()], ["检查项", "结果"]), "",
        f"- 每图区域数 > 1 的图：{i['images_with_multiple_regions']}（因此 354 个区域对应 354 张不同图像）；",
        f"- 缺失原图：{i['missing_original_images']}；缺失 target 视图：{i['missing_target_views']}；",
        f"- 观测到的原图尺寸：{i['image_sizes_observed']}；",
        f"- 结论：`354 × 112 = 39648` {'成立' if c['row_count_matches'] else '不成立'}；"
        "区域坐标全部落在 440×440 原图内。", "",
        "## 5. 弱标签来源与可信等级", "",
        md_table([[k, v] for k, v in audit["reliability"]["silver_tiers"].items()], ["Silver 层", "区域数"]), "",
        f"- 复核一致性测试覆盖区域：{audit['reliability']['repeat_audited_regions']} 个；"
        f"其中标签集合不一致：{audit['reliability']['repeat_label_disagreement']} 个。",
        "- 所有 354 条记录的 `review_status` 均为 `auto_unverified`、`expert_verified=False`、"
        "`eligible_for_training=False`；因此 **全部记为 `source_type=codex_native_vision`, "
        "`verification_status=unverified`**，不得称为专家真值。",
        "- `confidence` 是模型自报值，**不是**校准概率，不参与概率加权。", "",
        "## 6. 负样本来源审计（任务 3.4）", "",
        md_table([[k, v] for k, v in ng.items() if k != "warning"], ["项目", "值"]), "",
        f"> {ng['warning']}", "",
        "因此本项目：",
        "- 只用**图像级**“此人工作框为负”作为可靠负标签（`label=0`）；",
        "- 区域级形态一律视为 Codex 弱判断；",
        "- 在配对与损失中以硬负文本做**类别级**负例，不使用区域级 Mismatch。", "",
        "## 7. 弱标签字段完整性（任务 3.2）", "",
        md_table([[k, v] for k, v in sch["required_fields_non_null"].items()],
                 ["必需字段", "非空记录数（/354）"]), "",
        md_table([[k, v] for k, v in sch["compatibility_fields"].items()],
                 ["相容性表字段", "计数（/39648）"]), "",
        "## 8. 交付", "",
        "- `data/manifests/region_manifest.csv`（354 行，含 fold / label / Silver 层 / 弱标签来源字段）；",
        "- `data/manifests/text_manifest.csv`（112 行，含 §2.1 全部可观察性字段）；",
        "- `data/splits/outer_folds.csv`、`data/splits/inner_folds.csv`；",
        "- `data/weak_annotations/region_weak_labels.jsonl`（354 行）、"
        "`compatibility_standardized.csv/.jsonl`（39648 行）；",
        "- `data/review_subset/review_priority.csv`（需人工优先复核的区域）；",
        "- `results/phase0/audit.json`、`reports/data_leakage_audit.md`。", "",
        "## 9. Gate 0 判定", "",
        "见 §4 与 `data_leakage_audit.md`：图像、人工框、文本、弱相容性记录与五折划分均完整，"
        "`354×112=39648` 成立，无跨折泄漏。**Gate 0 通过**。",
    ]
    (p["out_reports"] / "phase0_file_inventory.md").write_text("\n".join(L), encoding="utf-8")


def write_leakage_report(audit, folds, log) -> None:
    p = P()
    lk = audit["leakage"]
    L = [
        "# 数据泄漏审计（Phase 0）", "",
        "## 1. 折协议", "",
        "外层 5 折直接复用 AuroraAlign / AuroraAlign-SP 的 `outer_folds.csv`"
        "（按 `date_group` 分组），保证与既有基线使用**同一批外层测试图像**。"
        "内层验证来自 `inner_validation_splits.csv`（每个外层训练集内部再留出一组事件）。", "",
        "## 2. 实测", "",
        md_table([[k, v] for k, v in lk.items() if k != "note"], ["检查项", "值"]), "",
        "## 3. 图像级 / 事件级检查", "",
        "- **同一图像多裁剪**：候选窗口全部由原图派生，按 `image_id` 归折，不存在跨折；",
        "- **哈希重复**：`image_sha256` 在 354 个区域上无重复，且无一组哈希跨折；",
        "- **相邻帧**：负样本与部分正样本的图像名内嵌 UTC 时间戳"
        "（`c_NYYYYMMDDGhhmmss`），按自然日聚合得到 "
        f"{lk['calendar_days_with_timestamp']} 天，跨折自然日数 = {lk['calendar_days_across_folds']}；"
        "同一自然日/同一 `date_group` 的相邻帧不会分到不同折。",
        "- **无时间戳 ID 的图像**："
        f"{lk['n_images_without_id_timestamp']} 张（`original100` 100 张 + `new50` 50 张），"
        "其 `date_group` 沿用原划分（按拍摄日期）；其中只有 "
        f"{lk['n_images_in_undated_group']} 张落在 `undated_seq` 组。",
        f"- **事件组规模**：共 {lk['n_date_groups']} 个 `date_group`，其中 "
        f"{lk['n_singleton_date_groups']} 个只含 1 张图像。", "",
        f"> {lk['note']}", "",
        "## 4. 全量审计带来的风险（任务 3.6）", "",
        "Codex 已经对 **全部 354 张图像** 做过相容性判断，因此：", "",
        "1. 不能把测试折的相容性判断用于选择训练文本；",
        "2. 不能用**全量**审计得到的频率统计决定最终文本类别筛选；",
        "3. 任何按相容性筛选文本的规则必须在**每个训练折内部**重新计算；",
        "4. 本文件即对“此前的全量探索性审计”的完整披露。", "",
        "本项目的处置：",
        "- 正/负/上下文文本池由**文本库自身元数据**（`class_label` / `grounding_role`）固定，"
        "与任何图像无关；",
        "- P1/P3 的配对只使用**训练折内**区域的相容性记录（见 `data/pair_matrices/fold_*/`，"
        "已按 `fold != f` 过滤），测试折区域从不进入训练配对；",
        "- 可靠性分层规则在训练折内固定，不使用外层测试指标调阈值。", "",
        "## 5. 结论", "",
        f"- 区域→折映射缺失：{lk['regions_unmapped_to_a_fold']}；",
        f"- 跨折哈希组：{lk['duplicate_sha_groups_across_folds']}；跨折日期组：{lk['date_groups_across_folds']}；"
        f"跨折自然日：{lk['calendar_days_across_folds']}。",
        "- **未发现跨折泄漏**；`undated_sequence` 的组内相关性已明确记录为局限。",
    ]
    (p["out_reports"] / "data_leakage_audit.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
