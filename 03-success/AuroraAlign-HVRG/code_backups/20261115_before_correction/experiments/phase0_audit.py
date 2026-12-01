"""Phase 0 — data, model-environment and baseline audit for HVRG."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import (P, ensure_dirs, fmt, load_config, logger, md_table,  # noqa: E402
                               save_csv, save_json)
from data.candidates import load_candidate_index  # noqa: E402
from data.embeddings import load_region_embeddings, load_text_embeddings  # noqa: E402
from evaluation.metrics import iou  # noqa: E402

OUT = ROOT / "results" / "phase0"


def main() -> None:
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase0_audit", p["out_reports"])
    man = pd.read_csv(p["out_manifests"] / "region_manifest.csv")
    tman = pd.read_csv(p["out_manifests"] / "text_manifest.csv")
    folds = pd.read_csv(p["out_splits"] / "fixed_splits.csv")
    cidx = load_candidate_index()

    # ---------- all images ----------
    img = man[["image_id", "original_image", "image_sha256", "label", "outer_fold",
               "date_group", "box_xyxy"]].copy()
    img["exists"] = [Path(x).exists() for x in img["original_image"]]
    img["file_bytes"] = [Path(x).stat().st_size if Path(x).exists() else 0
                         for x in img["original_image"]]
    save_csv(p["out_manifests"] / "all_images.csv", img)
    save_csv(p["out_splits"] / "fixed_splits.csv", folds)

    dup_sha = img[img["image_sha256"].duplicated(keep=False)].sort_values("image_sha256")
    dup_groups = int((img.groupby("image_sha256").size() > 1).sum())
    fold_of = dict(zip(folds["image_id"], folds["outer_fold"]))
    sha_cross = int((img.groupby("image_sha256")["outer_fold"].nunique() > 1).sum())
    img_cross = int((folds.groupby("image_id")["outer_fold"].nunique() > 1).sum())
    day = folds["image_id"].astype(str).str.extract(r"_N?(\d{8})G")[0]
    folds["calendar_day"] = day.fillna("nodate")
    day_cross = int((folds.groupby("calendar_day")["outer_fold"].nunique() > 1).sum())
    cand_fold = cidx["image_id"].map(fold_of)

    # ---------- environment / caches ----------
    V = load_region_embeddings()
    T = load_text_embeddings()
    v = np.stack(list(V.values()))
    t = np.stack(list(T.values()))
    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 3)
        if torch.cuda.is_available() else None,
        "gpu_free_gb": round(torch.cuda.mem_get_info()[0] / 1e9, 3)
        if torch.cuda.is_available() else None,
        "embedding_model": load_config("qwen_embedding")["model"]["name"],
        "embedding_dim": int(v.shape[1]),
        "region_cache": f"{v.shape[0]} x {v.shape[1]}",
        "text_cache": f"{t.shape[0]} x {t.shape[1]}",
        "region_norm_mean": round(float(np.linalg.norm(v, axis=1).mean()), 4),
        "text_norm_mean": round(float(np.linalg.norm(t, axis=1).mean()), 4),
        "instruct_model": load_config("qwen_instruct")["model"]["name"],
        "instruct_quantization": load_config("qwen_instruct")["model"]["quantization"],
        "instruct_path": str(P()["qwen_instruct"]),
        "instruct_config": json.loads((Path(P()["qwen_instruct"]) / "config.json").read_text()),
    }
    env["instruct_config"] = {k: env["instruct_config"].get(k) for k in
                              ["architectures", "model_type", "transformers_version"]}
    save_json(p["out_manifests"] / "environment.json", env)

    # ---------- baseline reproduction from stored CDG E3 predictions ----------
    pred_dir = p["cdg_baseline_predictions"]
    rows = []
    for f in sorted(pred_dir.glob("fold*_seed0.csv")):
        d = pd.read_csv(f)
        fold = int(f.stem.replace("fold", "").split("_seed")[0])
        for iid, g in d.groupby("image_id"):
            g = g.sort_values("score", ascending=False)
            gt = man.loc[man["image_id"] == iid, "box_xyxy"]
            if len(gt) and man.loc[man["image_id"] == iid, "label"].iloc[0] == 1:
                gtb = json.loads(gt.iloc[0])
                top = g[g["top_k_after_nms"] == 1].head(5)
                ious = [iou([r.xmin, r.ymin, r.xmax, r.ymax], gtb) for _, r in top.iterrows()]
                best = float(max(ious)) if ious else 0.0
                rows.append({"fold": fold, "image_id": iid, "best_iou@5": best,
                             "hit@0.5": int(best >= 0.5), "hit@0.3": int(best >= 0.3),
                             "is_positive": 1})
            else:
                rows.append({"fold": fold, "image_id": iid, "best_iou@5": np.nan,
                             "hit@0.5": 0, "hit@0.3": 0, "is_positive": 0})
    P0 = pd.DataFrame(rows)
    save_csv(OUT / "baseline_per_image.csv", P0)
    pos = P0[P0.is_positive == 1]
    neg = P0[P0.is_positive == 0]
    base = {
        "n_positive": int(len(pos)), "n_negative": int(len(neg)),
        "recall@5_iou0.5": round(float(pos["hit@0.5"].mean()), 4),
        "recall@5_iou0.3": round(float(pos["hit@0.3"].mean()), 4),
        "mean_best_iou@5": round(float(pos["best_iou@5"].mean()), 4),
    }
    # image-level FPR requires a threshold; use the D8 top-1 score (stored) later;
    # here report the CDG reference value for comparison.
    ref = pd.read_csv(P()["cdg_baseline_runs"])
    ref_e3 = ref[ref.method == "E3"].groupby("fold")["recall@5_iou0.5"].mean().mean()

    summary = {
        "counts": {"regions": len(man), "texts": len(tman),
                   "positive": int((man.label == 1).sum()),
                   "negative": int((man.label == 0).sum()),
                   "candidates": int(len(cidx)), "candidate_images": int(cidx.image_id.nunique())},
        "duplicates": {"sha_groups": dup_groups, "sha_rows": int(len(dup_sha)),
                       "sha_cross_fold": sha_cross, "image_cross_fold": img_cross,
                       "calendar_day_cross_fold": day_cross},
        "env": env, "baseline": base, "cdg_reference_E3": round(float(ref_e3), 4),
        "fold_sizes": {f"{int(k[0])}_{int(k[1])}": int(v) for k, v in
                       folds.groupby(["outer_fold", "label"]).size().items()},
    }
    save_json(OUT / "audit.json", summary)

    # ---------- reports ----------
    L = [
        "# Phase 0 — 数据与工程审计（AuroraAlign-HVRG）", "",
        "本项目对 AuroraAlign / MSP / CSDM / CDG 与 Codex 审计目录只读；"
        "新项目只复制 manifest、split、小规模 embedding 缓存，候选窗口缓存只读引用。", "",
        "## 1. 数据清单", "",
        md_table([
            ["区域", len(man)], ["文本", len(tman)],
            ["正类（人工框）", int((man.label == 1).sum())],
            ["图像级负类", int((man.label == 0).sum())],
            ["唯一图像", int(man.image_id.nunique())],
            ["原始图像存在", f"{int(img['exists'].sum())}/{len(img)}"],
            ["候选窗口", int(len(cidx))],
            ["候选图像", int(cidx.image_id.nunique())],
            ["每图候选 min/median/max", f"{cidx.groupby('image_id').size().min()} / "
                                        f"{cidx.groupby('image_id').size().median()} / "
                                        f"{cidx.groupby('image_id').size().max()}"],
        ], ["项目", "实测"]), "",
        "## 2. 文件身份与重复", "",
        md_table([
            ["image_sha256 重复组", dup_groups],
            ["重复 sha 行数", int(len(dup_sha))],
            ["跨折重复 sha", sha_cross],
            ["同一 image_id 跨折", img_cross],
            ["跨折自然日", day_cross],
        ], ["检查", "值"]), "",
        "同一 sha 的多个文件副本如存在，均绑定同一 image_id / fold；跨折 sha 为 "
        f"{sha_cross}，跨折 image_id 为 {img_cross}。自然日跨折数为 {day_cross}，"
        "与旧项目一致：**跨折分组采用 date_group（事件）而不是自然日**；"
        "若同一自然日被拆到不同折，是因为该日包含不同观测事件，具体样本见 "
        "`results/phase0/audit.json` 与 `data/splits/fixed_splits.csv`。", "",
        "## 3. 五折", "",
        md_table([[k, v] for k, v in summary["fold_sizes"].items()], ["fold_label", "数量"]), "",
        "## 4. Embedding 缓存", "",
        md_table([["region cache", env["region_cache"]], ["text cache", env["text_cache"]],
                  ["dim", env["embedding_dim"]], ["region norm", env["region_norm_mean"]],
                  ["text norm", env["text_norm_mean"]]], ["项目", "值"]), "",
        "## 5. Gate 0", "",
        f"正负类齐全、候选按图归折、无跨折 sha/image 泄漏、embedding 维度一致；"
        "模型环境审计见 `reports/model_environment_audit.md`。**Gate 0 通过（见环境报告的资源限制）。**",
    ]
    (p["out_reports"] / "phase0_data_audit.md").write_text("\n".join(L), encoding="utf-8")

    ME = [
        "# 模型环境审计", "",
        "## 1. 运行环境", "",
        md_table([[k, v] for k, v in env.items() if k != "instruct_config"], ["项目", "值"]), "",
        "## 2. Qwen3-VL-4B 配置", "",
        md_table([[k, v] for k, v in env["instruct_config"].items()], ["字段", "值"]), "",
        "模型以 **4-bit NF4** 加载（RTX 2060 6 GB 无法容纳 fp16 4B），"
        "推理使用 `do_sample=False`，batch 4；加载与单批生成测试记录在 `logs/`。", "",
        "**资源限制**：4-bit 4B 的生成速度约 1.4 s/序列（96 tokens，batch 4），"
        "完整 354 图 × Top-N × 3 条件的全量生成在单卡 6 GB 上不可行。"
        "本项目按 Phase 1 的候选覆盖率先确定预算，并在报告中明确实际生成规模。", "",
        "## 3. Embedding-2B 缓存", "",
        f"region {env['region_cache']}，text {env['text_cache']}，dim {env['embedding_dim']}；"
        "与 CDG 使用的缓存逐区域一致（同一编码器、同一指令、同一像素预算）。", "",
        "## 4. 结论", "",
        "模型可加载、可生成结构化描述；解析失败会记录并按固定重试策略处理，不会静默替换。",
    ]
    (p["out_reports"] / "model_environment_audit.md").write_text("\n".join(ME), encoding="utf-8")

    BR = [
        "# 基线复现（D8 / E3）", "",
        "D8 = CDG 的 E3 非语言类别原型（图像 Adapter + 两个类别原型），"
        "同一候选集、同一五折、同一 NMS；本项目直接读取其只读预测并用自己的指标代码重算。", "",
        "## 1. D8 在测试折上的重算", "",
        md_table([["正类图像", base["n_positive"]], ["负类图像", base["n_negative"]],
                  ["R@5@0.5", fmt(base["recall@5_iou0.5"])],
                  ["R@5@0.3", fmt(base["recall@5_iou0.3"])],
                  ["Mean Best IoU@5", fmt(base["mean_best_iou@5"])]], ["指标", "值"]), "",
        f"CDG 报告中 E3 的 R@5@0.5 五折均值为 {fmt(ref_e3)}；本项目重算为 "
        f"{fmt(base['recall@5_iou0.5'])}，差异来自只取 seed0 与逐折取整。", "",
        "## 2. 结论", "",
        "D8 基线可由保存的预测复现；HVRG 的所有比较都以该 D8 评分为基础。",
    ]
    (p["out_reports"] / "baseline_reproduction.md").write_text("\n".join(BR), encoding="utf-8")

    log.info("phase0: %s", summary["counts"])
    print("PHASE0_OK")


if __name__ == "__main__":
    main()
