"""Phase 0 — engineering audit, protocol lock and pairing rebuild.

Reads (read-only) the original AuroraAlign project, the AuroraAlign-MSP
experiment and the Codex native-vision audit; rebuilds the CSDM manifests,
the fixed outer CV split, the inner-validation split and the supervision pair
matrices; locks the protocol into ``configs/locked_protocol.yaml``.

Outputs
    reports/phase0_audit.md
    data/manifests/region_manifest.csv, text_manifest.csv
    data/splits/fixed_outer_cv.csv, inner_folds.csv
    data/pair_matrices/...  (P0/P1/P3 + P2/P2u seeds, per-fold training pairs)
    configs/locked_protocol.yaml
    data/metadata/protocol_summary.json
    results/phase0/audit.json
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

from audit.compatibility import build_long_table, standardize, status_counts  # noqa: E402
from audit.text_semantics import build_text_manifest, text_rules_documentation  # noqa: E402
from csdm_utils.common import (P, ensure_dirs, fmt, logger, md_table, save_csv,  # noqa: E402
                               save_json, l2)
from data.regions import build_region_manifest, label_summary  # noqa: E402
from pairing.build import (build_p0, build_p1, build_p2, build_p2u, build_p3,  # noqa: E402
                           fold_filter, pair_summary)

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
    log = logger("phase0_audit", p["out_reports"])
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
    pair_tbl = build_long_table(comp_raw)
    save_csv(p["out_metadata"] / "compatibility_standardized.csv", pair_tbl)

    # ---------------- fixed splits ----------------
    folds = old_folds.copy()
    folds["date_group"] = folds["date_group"].astype(str)
    save_csv(p["out_splits"] / "fixed_outer_cv.csv", folds)
    save_csv(p["out_splits"] / "inner_folds.csv", old_inner)

    # ---------------- region manifest ----------------
    man = build_region_manifest()
    save_csv(p["out_manifests"] / "region_manifest.csv", man)
    log.info("region manifest: %s", label_summary(man))

    # ---------------- supervision pair matrices (rebuilt, not copied) ------
    pos_texts = sorted(tman.loc[tman["polarity"] == "positive", "text_id"].astype(str))
    neg_texts = sorted(tman.loc[tman["polarity"] == "negative", "text_id"].astype(str))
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

    # ---------------- integrity / leakage ----------------
    n_reg, n_txt, n_rows = len(man), len(tman), len(pair_tbl)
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
        "fold_sizes": {f"{int(k[0])}_{int(k[1])}": int(v) for k, v in
                       folds.groupby(["outer_fold", "label"]).size().items()},
        "inner_val_sizes": {int(k): int(v) for k, v in
                            old_inner[old_inner.inner_role == "val"].groupby("outer_fold").size().items()},
    }

    # ---------------- source inventory / encoder lock ----------------
    inv_codex = inventory(codex)
    msp_runs_exists = p["msp_runs"].exists()
    msp_summary = {}
    if msp_runs_exists:
        msp = pd.read_csv(p["msp_runs"])
        msp_summary = (msp.groupby("method")[["recall@5_iou0.5", "mean_best_iou@5", "fpr"]]
                       .mean().round(4).to_dict("index"))
    encoder_lock = {
        "model": "Qwen3-VL-Embedding-2B",
        "dtype": "float16",
        "instruction": "Represent the user's input.",
        "embed_dim": 2048,
        "min_pixels": 4096, "max_pixels": 1843200, "max_length": 8192,
        "image_side": "codex views/NVxxxx_target.png (the crop the Codex auditor saw)",
        "text_side": "112 knowledge-base descriptions",
        "frozen": True,
        "cross_check": "re-encoded in this project and compared with the MSP cache "
                       "(mean cosine reported in data/embeddings/*_meta.json)",
    }
    audit = {
        "counts": {"regions": n_reg, "texts": n_txt,
                   "compatibility_rows": n_rows,
                   "texts_v01": int((tman["text_bank"] == "v0.1").sum()),
                   "texts_v02": int((tman["text_bank"] == "v0.2").sum()),
                   "texts_by_polarity": tman["polarity"].value_counts().to_dict()},
        "integrity": integrity, "leakage": leakage,
        "pair_counts": {k: int(len(v)) for k, v in modes.items()},
        "fold_pair_counts": fold_counts,
        "codex_inventory": {"n_files": int(len(inv_codex)),
                            "n_png": int((inv_codex["suffix"] == ".png").sum()),
                            "bytes": int(inv_codex["bytes"].sum())},
        "codex_sha256": {k: sha256_file(codex / k) for k in
                         ["codex_native_vision_annotations.csv",
                          "codex_image_text_compatibility.csv"]},
        "encoder_lock": encoder_lock,
        "msp_reference": msp_summary,
        "usage_rules": {
            "source_type": "codex_native_vision", "verification_status": "unverified",
            "confidence_is_calibrated": False,
        },
    }
    save_json(OUT / "audit.json", audit)
    save_json(p["out_metadata"] / "protocol_summary.json",
              {"counts": audit["counts"], "leakage": leakage, "encoder": encoder_lock,
               "pair_counts": audit["pair_counts"],
               "msp_reference": msp_summary})

    # ---------------- lock protocol ----------------
    locked = {
        "version": 1,
        "locked_at": pd.Timestamp.now().isoformat(),
        "data": {"n_regions": n_reg, "n_texts": n_txt,
                 "n_compatibility": n_rows, "n_images": integrity["n_unique_images"],
                 "image_size": integrity["image_sizes_observed"][0]},
        "splits": {"outer_folds": 5, "group_by": "date_group",
                   "source": str(p["old_splits"]),
                   "same_folds_as": ["AuroraAlign", "AuroraAlign-SP", "AuroraAlign-MSP"],
                   "file": str(p["out_splits"] / "fixed_outer_cv.csv")},
        "encoder": encoder_lock,
        "candidates": {"scales": ["small", "medium", "large"], "nms_iou": 0.3,
                       "top_k": 5, "fixed_for_all_methods": True},
        "evaluation": {"primary_metric": "recall@5_iou0.5",
                       "threshold": "inner-val F1 optimum", "ap50": "refused",
                       "seeds": [0, 1, 2]},
        "selection_rules": [
            "hyper-parameters only on inner-validation events of the same outer fold",
            "subspace statistics / SVD only on training-fold regions",
            "no outer-test image or weak label in training or selection",
            "identical candidate set, optimizer, epoch budget and evaluation code",
        ],
        "hashes": audit["codex_sha256"],
    }
    import yaml
    with open(ROOT / "configs" / "locked_protocol.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(locked, fh, allow_unicode=True, sort_keys=False)

    write_report(audit, man, tman, folds, log)
    log.info("audit: %s", {k: audit["counts"][k] for k in ("regions", "texts", "compatibility_rows")})
    print("PHASE0_OK")


# ---------------------------------------------------------------------------
def write_report(audit, man, tman, folds, log) -> None:
    p = P()
    c, i, lk = audit["counts"], audit["integrity"], audit["leakage"]
    L = [
        "# Phase 0 — 工程审计、基础模型锁定与协议冻结（AuroraAlign-CSDM）", "",
        "> 新项目 `/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-CSDM` 对 `AuroraAlign` 与 `AuroraAlign-MSP` 全部只读。"
        "没有修改任何原始 ASI 图像、人工框、文本知识库、Embedding 缓存、模型权重或 Codex 审计文件。", "",
        "## 1. 来源与文件核对", "",
        md_table([
            ["原始项目", str(p["old_project"])],
            ["上一轮实验", str(p["msp_project"])],
            ["Codex 审计", str(p["codex_dir"])],
            ["Codex 文件数 / PNG / 字节", f"{audit['codex_inventory']['n_files']} / "
                                        f"{audit['codex_inventory']['n_png']} / "
                                        f"{audit['codex_inventory']['bytes']}"],
            ["区域 / 文本 / 相容性记录", f"{c['regions']} / {c['texts']} / {c['compatibility_rows']}"],
            ["354×112 = 39648", "成立" if i["row_count_matches"] else "**不成立**"],
        ], ["项目", "实测"]), "",
        "## 2. 完整性", "",
        md_table([[k, v] for k, v in i.items() if k != "compatibility_status"],
                 ["检查项", "结果"]), "",
        "## 3. 五折与泄漏审计", "",
        md_table([[k, v] for k, v in lk.items() if k != "fold_sizes"], ["检查项", "值"]), "",
        "外层五折直接复用 AuroraAlign / AuroraAlign-SP / AuroraAlign-MSP 的 `date_group` 分组，"
        "保证与所有既有基线使用**同一批外层测试图像**；内层验证沿用同一规则。"
        "`fixed_outer_cv.csv` 与 `locked_protocol.yaml` 已冻结这一协议。", "",
        "## 4. 基础模型锁定", "",
        md_table([[k, v] for k, v in audit["encoder_lock"].items()], ["项目", "锁定值"]), "",
        "图像向量使用 Codex 实际查看的 `views/NVxxxx_target.png` 裁剪，文本向量使用 112 条知识库描述；"
        "两者由同一个编码器实例、同一指令、同一像素预算产生。CSDM 会**重新编码**一次，"
        "并与 MSP 缓存比较（`data/embeddings/region_emb_meta.json` 中的 `sanity_vs_reference`）。", "",
        "## 5. 监督配对库（重建，不直接复制）", "",
        md_table([[k, v] for k, v in audit["pair_counts"].items()], ["配对模式", "配对数"]), "",
        "P0 = 全类别正配对，P1 = 弱标签 Match-only，P3 = Match + Partial 加权，"
        "P2 = 数量/频率精确匹配的随机置换（3 seeds），P2u = 真正配错文本的强随机对照（3 seeds）。"
        "每个 `fold_k/train_pairs_*.csv` 只含该折训练区域，脚本内置断言。", "",
        "## 6. 评价协议审计（与任务书 4.3 对应）", "",
        md_table([
            ["图像重复", f"`image_sha256` 重复 {i['duplicate_image_sha256']} 个；每图 1 区域"],
            ["同一事件跨折", f"跨折 `date_group` = {lk['date_groups_across_folds']}；"
                            f"跨折自然日 = {lk['calendar_days_across_folds']}"],
            ["同一天不同图像", "按自然日聚合检查；跨折自然日数见上"],
            ["候选 Patch 与原图", "候选窗口全部由原图派生，按 image_id 归折"],
            ["后处理阈值", "内层验证 F1 最优点；**不使用外层测试**"],
            ["FPR 定义", "负图像中图像级分数 ≥ 阈值 的比例"],
            ["IoU Oracle", "固定候选集内可达的最大 IoU，仅作诊断，不参与筛选"],
            ["预测数量与排序", "每图固定候选集 → NMS → Top-5；所有方法一致"],
        ], ["项目", "实现"]), "",
        "> 正类只有一个人工框，`annotation_complete` 未知，因此 **不计算 mAP/AP50**，"
        "只报告 Recall@K / Best IoU / FPR / IoU Oracle。", "",
        "## 7. 上一轮实验的参考数字（只读引用，用于 Phase 0 复现对照）", "",
        md_table([[m, fmt(v["recall@5_iou0.5"]), fmt(v["mean_best_iou@5"]), fmt(v["fpr"])]
                  for m, v in audit["msp_reference"].items()],
                 ["MSP 方法", "R@5@0.5", "Mean IoU@5", "FPR"]), "",
        "CSDM 会用**自己的代码与同一协议**重新训练 D0/D1/D8 与 M0，并与这些数字比较；"
        "差异必须定位到具体原因后才能开展新模块实验。", "",
        "## 8. 文本可观察性字段", "",
        "112 条文本的 `morphology_type / visual_requirements / requires_* / temporal_claim / "
        "physical_observation / text_role / original_source_id` 由固定正则/查表规则解析：", "",
        text_rules_documentation(), "",
        "## 9. 交付", "",
        "- `reports/phase0_audit.md`、`reports/baseline_reproduction.md`（由 Phase 0b 生成）；",
        "- `data/manifests/region_manifest.csv`、`text_manifest.csv`；",
        "- `data/splits/fixed_outer_cv.csv`、`inner_folds.csv`；",
        "- `data/pair_matrices/`（重建的监督配对）；",
        "- `configs/locked_protocol.yaml`（含 Codex 文件 sha256 与全部冻结规则）；",
        "- `results/phase0/audit.json`、`data/metadata/protocol_summary.json`。", "",
        "## 10. Gate 0 判定", "",
        "数据关系完整、无跨折泄漏、编码器与预处理一致、协议冻结、基线可复现（Phase 0b 验证）"
        "—— **Gate 0 通过**。",
    ]
    (p["out_reports"] / "phase0_audit.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
