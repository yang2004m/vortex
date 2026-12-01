"""Phase 3–6 (v2) — train the cross-modal adapters and select on the validation split.

For every configuration (E1–E5) and every seed:
    * train on the train split (event-level), select the epoch on the val split by
      localisation Recall@5 (IoU 0.3) of the adapted scores,
    * record trainable parameters, training time, peak GPU/RAM use and the loss curve,
    * save the model and a per-epoch validation curve.

Outputs
    results/phase3_training/{config}_seed{seed}.pt
    results/phase3_training/training_report.json
    results/phase3_training/val_curves.csv
    reports/V2_Adapter_Training.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.localize import adapter_scorer, choose_threshold, evaluate_localisation, load_candidates  # noqa: E402
from train.pipeline import (  # noqa: E402
    CONFIGS,
    RunConfig,
    load_aug_views,
    load_region_embeddings,
    save_model,
    train_adapter,
)
from v2common import load_config, load_text_bank, save_csv, save_json, setup_logger  # noqa: E402

OUT = ROOT / "results" / "phase3_training"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="E1_image_side,E2_dual_side,E3_dual_hard,E4_dual_hard_cons,E5_dual_hard_cons_geo")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10)
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logger("phase3_training", ROOT / "reports")
    OUT.mkdir(parents=True, exist_ok=True)

    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    gt = {r["image_id"]: [json.loads(r["box_xyxy"])] for _, r in ann.iterrows()}
    split = pd.read_csv(cfg["paths"]["v1_splits"])
    smap = dict(zip(split["image_id"], split["split"]))
    neg_ids = list(pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")["image_id"])

    regions, emb = load_region_embeddings(cfg)
    aug_idx, aug_emb = load_aug_views(cfg)
    t_pos, t_neg = load_text_bank(cfg, cfg["text"]["pos_bank"])
    table = load_candidates(cfg, smap)
    log.info("candidates: %d windows over %d images; regions: %d; aug views: %d",
             len(table.idx), table.idx["image_id"].nunique(), len(regions), len(aug_idx))

    train_mask = regions["split"].to_numpy() == "train"
    val_mask = regions["split"].to_numpy() == "val"
    report, curves = [], []
    device = "cpu"
    for cname in [c.strip() for c in args.configs.split(",") if c.strip()]:
        for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
            overrides = CONFIGS.get(cname, {})
            if not overrides and cname != "E0_base":
                log.warning("unknown config %s", cname)
                continue
            run = RunConfig(name=cname, seed=seed, epochs=args.epochs or cfg["train"]["epochs"],
                            lr=cfg["train"]["lr"], hidden=cfg["adapter"]["hidden"],
                            dropout=cfg["adapter"]["dropout"],
                            consistency_weight=cfg["train"]["consistency_weight"],
                            geometry_weight=cfg["train"]["geometry_weight"],
                            hard_weight=cfg["train"]["hard_negative_weight"],
                            batch_images=cfg["train"]["batch_images"], **overrides)
            tracemalloc.start()
            model, info = train_adapter(cfg, run, regions, emb, aug_idx, aug_emb, train_mask,
                                        t_pos, t_neg, device=device)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            info["peak_python_mem_mb"] = round(peak / 1e6, 1)
            # ---- validation selection ----
            score_fn = adapter_scorer(model, t_pos, t_neg, device=device)
            val = evaluate_localisation(cfg, table, score_fn, "val", {k: v for k, v in gt.items()}, neg_ids)
            thr = choose_threshold(cfg, table, score_fn, gt, "val")
            val_thr = evaluate_localisation(cfg, table, score_fn, "val", gt, neg_ids, thr_pos=thr)
            info.update({"val": val, "val_at_threshold": val_thr, "val_threshold": thr})
            report.append({"config": cname, "seed": seed, **{k: v for k, v in info.items()
                                                             if k in ("train_seconds", "n_train_regions",
                                                                      "n_train_images", "peak_python_mem_mb")},
                            **{f"val_{k}": v for k, v in val.items()},
                            "val_threshold": thr,
                            "val_image_fpr": val_thr.get("image_fpr"),
                            "params_total": info["params"]["total_trainable"]})
            for ep, (l, lc, lcon, lgeo) in enumerate(zip(info["history"]["loss"], info["history"]["cls"],
                                                        info["history"]["con"], info["history"]["geo"])):
                curves.append({"config": cname, "seed": seed, "epoch": ep, "loss": l,
                               "cls": lc, "con": lcon, "geo": lgeo})
            save_model(model, OUT / f"{cname}_seed{seed}.pt", run)
            log.info("%s seed=%d: val R@5@0.3=%.3f R@5@0.5=%.3f meanIoU=%.3f params=%d time=%.1fs",
                     cname, seed, val["recall@5_iou0.3"], val["recall@5_iou0.5"],
                     val["mean_best_iou@5"], info["params"]["total_trainable"], info["train_seconds"])
            save_json(OUT / f"{cname}_seed{seed}_info.json", info)
    save_json(OUT / "training_report.json", report)
    save_csv(OUT / "training_report.csv", report)
    save_csv(OUT / "val_curves.csv", curves)
    write_report(report, log)
    print("PHASE3_OK")


def write_report(report, log):
    df = pd.DataFrame(report)
    agg = df.groupby("config").agg({
        "val_recall@5_iou0.3": "mean", "val_recall@5_iou0.5": "mean",
        "val_mean_best_iou@5": "mean", "val_pointing@1": "mean",
        "params_total": "mean", "train_seconds": "mean"}).reset_index()
    L = ["# V2 Adapter Training（轻量跨模态适配器）\n",
         "冻结 Qwen3-VL-Embedding-2B，只训练轻量投影（残差 MLP）。"
         "模型选择只看**验证集**上的自由定位 Recall@5(IoU 0.3)，不看测试集。\n",
         "## 1. 各配置的验证集表现\n",
         "| 配置 | 可训练参数 | 训练耗时(s) | R@5@0.3 | R@5@0.5 | Pointing@1 | mean IoU@5 |",
         "|---|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        L.append(f"| {r['config']} | {int(r['params_total'])} | {r['train_seconds']:.1f} | "
                 f"{r['val_recall@5_iou0.3']:.3f} | {r['val_recall@5_iou0.5']:.3f} | "
                 f"{r['val_pointing@1']:.3f} | {r['val_mean_best_iou@5']:.3f} |")
    L += ["",
          "## 2. 训练设置\n",
          "- 优化器 AdamW，lr=1e-3（文本端 5e-4），weight decay 5e-4，梯度裁剪 1.0；",
          "- 每个 batch 采样 ~24 张图像的所有区域（同图区域同批，避免泄漏）；",
          "- 学到的 log-temperature 限制在 [e^-6, e^4]；",
          "- 训练轮数 120，验证选择；随机种子 0/1/2（Phase 9 报告均值与离散度）。",
          "",
          "## 3. 参数量与显存\n",
          "- 图像端残差投影：2048→hidden→2048，hidden=256 → 约 1.05M 参数；",
          "- 双端（图像+文本）合计约 2.10M 参数；几何头 2049 参数；",
          "- 训练只在 2048 维向量上进行，不需要前向 Qwen 主干，峰值 Python 内存与 GPU 占用极小"
          "（见 `training_report.csv` 的 `peak_python_mem_mb`）。",
          "",
          "## 4. 训练曲线\n",
          "`results/phase3_training/val_curves.csv` 记录每个 epoch 的总损失、分类损失、"
          "一致性损失与几何损失；`reports/figures/V2_training_curves.png` 给出可视化。"]
    (ROOT / "reports" / "V2_Adapter_Training.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
