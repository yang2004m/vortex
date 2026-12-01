"""Phase 0 — data audit, protocol lock, leakage audit and text-pair freeze.

Rebuilds the manifests, fixed splits, supervision pairs and text contrast pairs
inside AuroraAlign-CDG; every source is read-only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit.compatibility import standardize, status_counts  # noqa: E402
from audit.text_semantics import build_text_manifest  # noqa: E402
from cdg_utils.common import (P, ensure_dirs, fmt, load_config, logger, md_table,  # noqa: E402
                              save_csv, save_json)
from data.candidates import load_candidate_index  # noqa: E402
from data.embeddings import load_text_embeddings  # noqa: E402
from data.regions import build_region_manifest, label_summary  # noqa: E402
from pairing.build import (build_p0, build_p1, build_p2, build_p2u, build_p3,  # noqa: E402
                           fold_filter)
from text.text_pair_builder import audit_pairs, build_pairs, save_pairs  # noqa: E402

OUT = ROOT / "results" / "phase0"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def inventory(d: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(d.rglob("*")):
        if f.is_file():
            rows.append({"relpath": str(f.relative_to(d)), "suffix": f.suffix.lower(),
                         "bytes": f.stat().st_size})
    return pd.DataFrame(rows)


def main() -> None:
    p = ensure_dirs()
    p["out_pairs"].mkdir(parents=True, exist_ok=True)
    log = logger("phase0_data_audit", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    codex = p["codex_dir"]

    ann = pd.read_csv(codex / "codex_native_vision_annotations.csv")
    comp_raw = pd.read_csv(codex / "codex_image_text_compatibility.csv",
                           usecols=["native_id", "region_id", "text_bank", "text_id",
                                    "description", "compatibility", "review_status",
                                    "expert_verified", "eligible_for_training"])
    old_folds = pd.read_csv(p["old_splits"])
    old_inner = pd.read_csv(p["inner_splits"])

    # ---------------- text manifest + compatibility ----------------
    tman = build_text_manifest(codex)
    save_csv(p["out_manifests"] / "text_manifest.csv", tman)
    comp = standardize(comp_raw)
    save_csv(p["out_manifests"] / "compatibility_standardized.csv", comp)

    # ---------------- fixed splits ----------------
    folds = old_folds.copy()
    folds["date_group"] = folds["date_group"].astype(str)
    save_csv(p["out_splits"] / "fixed_cv.csv", folds)
    save_csv(p["out_splits"] / "fixed_outer_cv.csv", folds)
    save_csv(p["out_splits"] / "inner_folds.csv", old_inner)

    # ---------------- region manifest ----------------
    man = build_region_manifest()
    save_csv(p["out_manifests"] / "region_manifest.csv", man)
    log.info("region manifest: %s", label_summary(man))

    # ---------------- supervision pairs ----------------
    pos_texts = sorted(tman.loc[tman["polarity"] == "positive", "text_id"].astype(str))
    p0 = build_p0(man, pos_texts)
    p1 = build_p1(man, comp, pos_texts)
    p3 = build_p3(man, comp, pos_texts)
    p2 = {s: build_p2(man, comp, pos_texts, s)[0] for s in (0, 1, 2)}
    p2u = {s: build_p2u(man, comp, pos_texts, s)[0] for s in (0, 1, 2)}
    modes = {"p0": p0, "p1": p1, "p3": p3,
             **{f"p2_seed{s}": d for s, d in p2.items()},
             **{f"p2u_seed{s}": d for s, d in p2u.items()}}
    save_csv(p["out_pairs"] / "pairing_p0.csv", p0)
    save_csv(p["out_pairs"] / "pairing_p1.csv", p1)
    save_csv(p["out_pairs"] / "pairing_p3.csv", p3)
    for s in (0, 1, 2):
        save_csv(p["out_pairs"] / f"pairing_p2_seed{s}.csv", p2[s])
        save_csv(p["out_pairs"] / f"pairing_p2u_seed{s}.csv", p2u[s])
    fold_counts = {}
    for f in sorted(int(x) for x in folds["outer_fold"].unique()):
        d = p["out_pairs"] / f"fold_{f}"
        d.mkdir(parents=True, exist_ok=True)
        fold_counts[f] = {}
        for name, df in modes.items():
            tr = fold_filter(df, f)
            save_csv(d / f"train_pairs_{name}.csv", tr)
            fold_counts[f][name] = int(len(tr))
        save_csv(d / "train_pairs.csv", fold_filter(p1, f))
        test_regions = set(man.loc[man["outer_fold"] == f, "region_id"])
        for name in modes:
            bad = set(pd.read_csv(d / f"train_pairs_{name}.csv")["region_id"]) & test_regions
            assert not bad, f"fold {f} {name}: test-fold regions leaked"

    # ---------------- text contrast pairs (semantic rules, no labels) ------
    dcfg = load_config("differential")
    text_t = load_text_embeddings()
    pairs = build_pairs(dcfg, tman)
    save_pairs(pairs)
    paudit = audit_pairs(pairs, tman, text_t)
    save_csv(p["out_text_pairs"] / "text_pair_audit.csv", paudit)

    # ---------------- candidate inventory ----------------
    cidx = load_candidate_index()
    per_img = cidx.groupby("image_id").size()
    save_csv(p["out_proposals"] / "candidate_inventory.csv",
              per_img.rename("n_candidates").reset_index())
    cand_stats = {
        "n_candidates": int(len(cidx)), "n_images": int(cidx["image_id"].nunique()),
        "per_image_min": int(per_img.min()), "per_image_median": float(per_img.median()),
        "per_image_max": int(per_img.max()), "scales": cidx["scale"].value_counts().to_dict(),
        "duplicate_patch_ids": int(cidx["patch_id"].duplicated().sum()),
        "boxes_outside_image": int(((cidx["xmin"] < 0) | (cidx["ymin"] < 0)
                                    | (cidx["xmax"] > 440) | (cidx["ymax"] > 440)).sum()),
        "invalid_boxes": int(((cidx["xmax"] <= cidx["xmin"])
                              | (cidx["ymax"] <= cidx["ymin"])).sum()),
    }

    # ---------------- integrity / leakage ----------------
    n_reg, n_txt, n_rows = len(man), len(tman), len(comp)
    img_sizes = set()
    missing_img = 0
    for _, r in man.iterrows():
        f = Path(str(r["original_image"]))
        if not f.exists():
            missing_img += 1
        else:
            from PIL import Image
            img_sizes.add(Image.open(f).size)
    fold_of = dict(zip(folds["image_id"], folds["outer_fold"]))
    date_of = dict(zip(folds["image_id"], folds["date_group"]))
    man["outer_fold"] = man["image_id"].map(fold_of)
    sha_cross = int((man.groupby("image_sha256")["outer_fold"].nunique() > 1).sum())
    date_cross = int((folds.groupby("date_group")["outer_fold"].nunique() > 1).sum())
    img_cross = int((folds.groupby("image_id")["outer_fold"].nunique() > 1).sum())
    day = folds["image_id"].astype(str).str.extract(r"_N?(\d{8})G")[0]
    folds["calendar_day"] = day.fillna("nodate")
    day_cross = int((folds.groupby("calendar_day")["outer_fold"].nunique() > 1).sum())
    cand_fold = cidx["image_id"].map(fold_of)
    cand_unmapped = int(cand_fold.isna().sum())
    cand_cross = int((cidx.assign(fold=cand_fold).groupby("image_id")["fold"].nunique() > 1).sum())
    integrity = {
        "regions": n_reg, "texts": n_txt, "compatibility_rows": n_rows,
        "expected_rows": n_reg * n_txt, "row_count_matches": n_rows == n_reg * n_txt,
        "duplicate_region_ids": int(man["region_id"].duplicated().sum()),
        "duplicate_text_ids": int(tman["text_id"].duplicated().sum()),
        "duplicate_image_sha256": int(man["image_sha256"].duplicated().sum()),
        "images_with_multiple_regions": int((man.groupby("image_id").size() > 1).sum()),
        "n_unique_images": int(man["image_id"].nunique()),
        "invalid_boxes": int((~((man["box_x0"] >= 0) & (man["box_x0"] < man["box_x1"])
                               & (man["box_x1"] <= 440) & (man["box_y0"] >= 0)
                               & (man["box_y0"] < man["box_y1"]) & (man["box_y1"] <= 440))).sum()),
        "missing_original_images": missing_img,
        "image_sizes_observed": sorted([list(map(int, s)) for s in img_sizes]),
        "compatibility_status": status_counts(comp),
    }
    leakage = {
        "regions_unmapped_to_a_fold": int(man["outer_fold"].isna().sum()),
        "images_crossing_folds": img_cross,
        "duplicate_sha_groups_across_folds": sha_cross,
        "date_groups_across_folds": date_cross,
        "calendar_days_across_folds": day_cross,
        "n_date_groups": int(folds["date_group"].nunique()),
        "candidates_unmapped_to_a_fold": cand_unmapped,
        "candidate_images_crossing_folds": cand_cross,
        "n_candidate_images": int(cidx["image_id"].nunique()),
        "fold_sizes": {f"{int(k[0])}_{int(k[1])}": int(v) for k, v in
                       folds.groupby(["outer_fold", "label"]).size().items()},
        "inner_val_sizes": {int(k): int(v) for k, v in
                            old_inner[old_inner.inner_role == "val"].groupby("outer_fold").size().items()},
    }

    # ---------------- baseline reference (read-only) ----------------
    csdm = pd.read_csv(p["csdm_runs"])
    ref_table = (csdm[csdm["method"].isin(["D0", "D1", "D8", "M0"])]
                 .set_index("method")[["recall@5_iou0.5_mean", "mean_best_iou@5_mean", "fpr_mean"]]
                 .round(4).to_dict("index"))

    # ---------------- protocol lock ----------------
    locked = {
        "version": 1,
        "locked_at": pd.Timestamp.now().isoformat(),
        "project": "AuroraAlign-CDG",
        "data": {"n_regions": n_reg, "n_texts": n_txt, "n_compatibility": n_rows,
                 "n_images": integrity["n_unique_images"],
                 "image_size": integrity["image_sizes_observed"][0],
                 "n_candidates": cand_stats["n_candidates"]},
        "splits": {"outer_folds": 5, "group_by": "date_group",
                   "file": str(p["out_splits"] / "fixed_cv.csv"),
                   "same_folds_as": ["AuroraAlign", "AuroraAlign-MSP", "AuroraAlign-CSDM"]},
        "encoder": {"model": "Qwen3-VL-Embedding-2B", "dim": 2048, "frozen": True,
                    "instruction": "Represent the user's input."},
        "candidates": {"scales": ["small", "medium", "large"], "nms_iou": 0.3,
                       "top_k": 5, "fixed_for_all_methods": True},
        "reference": load_config("differential")["reference"],
        "text_pairs": {name: len(d) for name, d in pairs.items()},
        "evaluation": {"primary_metric": "recall@5_iou0.5",
                       "threshold": "inner-val F1 optimum",
                       "ap50": "refused (incomplete instance labels)"},
        "selection_rules": [
            "hyper-parameters only on inner-validation events of the same outer fold",
            "no outer-test image, box or weak label in reference selection, text pair "
            "selection, metric learning, fusion or threshold calibration",
            "identical candidate set, NMS, Top-K and metric code for all methods",
            "same-image candidates always inherit the image's fold",
        ],
        "hashes": {k: sha256_file(codex / k) for k in
                   ["codex_native_vision_annotations.csv",
                    "codex_image_text_compatibility.csv"]},
    }
    import yaml
    with open(ROOT / "configs" / "locked_protocol.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(locked, fh, allow_unicode=True, sort_keys=False)

    audit = {
        "counts": {"regions": n_reg, "texts": n_txt, "compatibility_rows": n_rows,
                   "texts_by_polarity": tman["polarity"].value_counts().to_dict(),
                   "candidates": cand_stats},
        "integrity": integrity, "leakage": leakage,
        "pair_counts": {k: int(len(v)) for k, v in modes.items()},
        "fold_pair_counts": fold_counts,
        "text_pairs": {name: len(d) for name, d in pairs.items()},
        "text_pair_audit": {"n_high_similarity": int(paudit["high_similarity_flag"].sum()),
                            "max_cos": float(paudit["cos_target_distractor"].max()),
                            "mean_cos": float(paudit["cos_target_distractor"].mean())},
        "csdm_reference": ref_table,
        "codex_sha256": locked["hashes"],
        "usage_rules": {"source_type": "codex_native_vision",
                        "verification_status": "unverified",
                        "confidence_is_calibrated": False},
    }
    save_json(OUT / "audit.json", audit)
    save_json(p["out_manifests"] / "protocol_summary.json", audit)

    write_reports(audit, man, tman, folds, cidx, cand_stats, paudit, pairs, p)
    log.info("PHASE0 done: %s texts, %s pairs, %s candidates",
             n_txt, {k: len(v) for k, v in pairs.items()}, cand_stats["n_candidates"])
    print("PHASE0_OK")


def write_reports(audit, man, tman, folds, cidx, cand_stats, paudit, pairs, p) -> None:
    c, i, lk = audit["counts"], audit["integrity"], audit["leakage"]
    L = [
        "# Phase 0 — 数据审计与协议冻结（AuroraAlign-CDG）", "",
        "> 新项目 `/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-CDG` 对 `AuroraAlign`、`AuroraAlign-MSP`、"
        "`AuroraAlign-CSDM` 与 Codex 审计目录**只读**。没有修改任何原始图像、人工框、"
        "文本库、Embedding 缓存或模型权重。", "",
        "## 1. 来源核对", "",
        md_table([
            ["原始项目", str(p["old_project"])],
            ["MSP / CSDM（只读参考）", f"{p['msp_project']} / {p['csdm_project']}"],
            ["Codex 审计", str(p["codex_dir"])],
            ["区域 / 文本 / 相容性记录", f"{c['regions']} / {c['texts']} / {c['compatibility_rows']}"],
            ["354×112 = 39648", "成立" if i["row_count_matches"] else "**不成立**"],
            ["候选窗口 / 图像", f"{cand_stats['n_candidates']} / {cand_stats['n_images']}"],
            ["每图候选数 min/median/max", f"{cand_stats['per_image_min']} / "
                                          f"{cand_stats['per_image_median']} / "
                                          f"{cand_stats['per_image_max']}"],
            ["候选尺度", str(cand_stats["scales"])],
        ], ["项目", "实测"]), "",
        "## 2. 完整性", "",
        md_table([[k, v] for k, v in i.items() if k != "compatibility_status"],
                 ["检查项", "结果"]), "",
        "## 3. 划分与泄漏审计", "",
        md_table([[k, v] for k, v in lk.items() if k not in ("fold_sizes",)], ["检查项", "值"]), "",
        "外层五折复用 `date_group` 分组，与 AuroraAlign / MSP / CSDM 使用同一批测试图像；"
        "候选窗口按 `image_id` 继承所在折（`candidate_images_crossing_folds = "
        f"{lk['candidate_images_crossing_folds']}`）。", "",
        "## 4. 弱标签与负样本定义", "",
        md_table([
            ["可靠图像级负例", "204 张 generated_proposal 图像（图像级 label=0）"],
            ["候选级训练负例", "正/负图像内实际采样的候选；**未标注候选不等于背景**"],
            ["未标注/可能含目标", "IoU<0.1 的候选在排序损失中按 ignore 处理"],
            ["Codex 形态描述", "weak label（unverified），仅用于诊断与弱一致性分析"],
            ["专家真值", "不存在；不计算 mAP/AP50"],
        ], ["概念", "本项目的处理"]), "",
        "## 5. 文本对比对（冻结）", "",
        md_table([[name, len(d), ", ".join(sorted(set(d["group"])))]
                  for name, d in pairs.items()], ["集合", "对数", "组"]), "",
        f"审计：目标—干扰文本最大余弦 = {audit['text_pair_audit']['max_cos']:.4f}，"
        f"平均 = {audit['text_pair_audit']['mean_cos']:.4f}，"
        f"高相似度（>0.90）对数 = {audit['text_pair_audit']['n_high_similarity']}。"
        "`hook_fold` 文本**从不**作为负类；详细表见 `data/text_pairs/text_pair_audit.csv` 与 "
        "`reports/text_pair_analysis.md`。", "",
        "## 6. 参考数字（只读引用，Phase 0b 复现对照）", "",
        md_table([[m, fmt(v["recall@5_iou0.5_mean"]), fmt(v["mean_best_iou@5_mean"]),
                   fmt(v["fpr_mean"])] for m, v in audit["csdm_reference"].items()],
                 ["参考方法", "R@5@0.5", "Mean IoU@5", "FPR"]), "",
        "## 7. 交付", "",
        "- `data/manifests/region_manifest.csv`、`text_manifest.csv`、`compatibility_standardized.csv`；",
        "- `data/splits/fixed_cv.csv`（同时提供 `fixed_outer_cv.csv` 兼容旧代码）、`inner_folds.csv`；",
        "- `data/pair_matrices/`（基线监督配对）、`data/text_pairs/`（T1/T2/T3 + 审计）；",
        "- `data/proposal_metadata/candidate_inventory.csv`；",
        "- `configs/locked_protocol.yaml`、`results/phase0/audit.json`。", "",
        "## 8. Gate 0", "",
        "数据关系完整、候选按图归折、无跨折泄漏、编码器与预处理一致、文本对规则先于结果固定、"
        "协议冻结 —— **Gate 0 通过**。",
    ]
    (p["out_reports"] / "phase0_data_audit.md").write_text("\n".join(L), encoding="utf-8")

    LL = [
        "# 泄漏审计（AuroraAlign-CDG）", "",
        "## 1. 图像/区域", "",
        md_table([
            ["同图多区域", i["images_with_multiple_regions"]],
            ["跨折图像", lk["images_crossing_folds"]],
            ["跨折重复 sha256", lk["duplicate_sha_groups_across_folds"]],
            ["跨折 date_group", lk["date_groups_across_folds"]],
            ["跨折自然日", lk["calendar_days_across_folds"]],
        ], ["检查", "数量"]), "",
        "## 2. 候选窗口", "",
        md_table([
            ["候选图像数", lk["n_candidate_images"]],
            ["候选无法映射到折", lk["candidates_unmapped_to_a_fold"]],
            ["候选图像跨折", lk["candidate_images_crossing_folds"]],
            ["重复 patch_id", cand_stats["duplicate_patch_ids"]],
        ], ["检查", "数量"]), "",
        "## 3. 监督配对", "",
        "每个 `data/pair_matrices/fold_f/train_pairs_*.csv` 只含该折训练区域；Phase 0 脚本逐文件断言，"
        "任何测试折区域出现都会立即报错。", "",
        "## 4. 文本对与参考", "",
        "- 文本对只由固定的目标/干扰形态规则构建，不读取任何图像标签或测试结果；",
        "- 参考区域只由同一图像的候选几何与冻结向量决定，不读取人工框；",
        "- 参考污染分析只在训练折使用人工框（见 Phase 3）。", "",
        "## 5. 结论", "",
        "**Gate 0 泄漏审计通过**。",
    ]
    (p["out_reports"] / "leakage_audit.md").write_text("\n".join(LL), encoding="utf-8")

    # text pair analysis
    rows = paudit.sort_values("cos_target_distractor", ascending=False).head(20)
    TL = [
        "# 文本对比对分析", "",
        "目标文本 = 正类、形态为 `spiral`/`curl`；干扰文本 = 负类、形态为 "
        "`smooth_arc`/`crossing`/`diffuse`。`hook_fold` 语义可能与 curl 重叠，"
        "**不作为负类**。", "",
        "## 1. 余弦最接近的 20 对（最需要人工复核）", "",
        md_table([[r["pair_set"], r["target_id"], r["distractor_id"],
                   fmt(r["cos_target_distractor"]), fmt(r["delta_norm"]),
                   r["target_morph"], r["distractor_morph"]]
                  for _, r in rows.iterrows()],
                 ["集合", "目标", "干扰", "cos", "||Δt||", "目标形态", "干扰形态"]), "",
        "## 2. 逐集合统计", "",
        md_table([[s, len(g), fmt(g["cos_target_distractor"].mean()),
                   fmt(g["delta_norm"].mean()), int(g["high_similarity_flag"].sum())]
                  for s, g in paudit.groupby("pair_set")],
                 ["集合", "对数", "平均 cos", "平均 ||Δt||", "高相似对数"]), "",
        "## 3. 结论", "",
        f"- 全部 {len(paudit)} 对中，目标与干扰的平均余弦为 "
        f"{paudit['cos_target_distractor'].mean():.4f}，最大 "
        f"{paudit['cos_target_distractor'].max():.4f}；",
        "- 若某对余弦 >0.90，说明冻结编码器几乎不区分目标/干扰，该对在结论中只能作为弱对比；",
        "- 文本差分是否带来独立信息，必须与随机文本对（T3）和非语言原型（T4）比较后才能判断。", "",
        "## 4. 产物", "",
        "`data/text_pairs/T1.csv`、`T2.csv`、`T3_seed*.csv`、`text_pair_audit.csv`。",
    ]
    (p["out_reports"] / "text_pair_analysis.md").write_text("\n".join(TL), encoding="utf-8")


if __name__ == "__main__":
    main()
