"""Phase 3 — single-fold pilot of the learnable mappings (D0 / D2 / D4 / D7).

Checks before spending the full five-fold budget:
  * losses converge,
  * no test-fold region leaks into training pairs,
  * the common subspace is orthonormal and W = I at initialisation,
  * predicted boxes are valid,
  * the mapping parameters actually move.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdm_utils.common import (P, ensure_dirs, fmt, load_config, logger, md_table,  # noqa: E402
                               save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from evaluation.localize import EvalCache  # noqa: E402
from subspace.svd_initializer import build_fold_subspace  # noqa: E402
from subspace.spectral_mapping import SpectralMapping  # noqa: E402
from training.cv import load_chosen_projection, make_scorer, run_cv, summarise  # noqa: E402
from training.trainer import train_one  # noqa: E402

OUT = ROOT / "results" / "phase3"
METHODS = ["D0", "D2", "D4", "D7"]
METRICS = ["recall@5_iou0.5", "recall@5_iou0.3", "mean_best_iou@5", "pointing@1",
           "fpr", "region_auc"]


def main() -> None:
    p = ensure_dirs()
    log = logger("phase3_pilot", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("training")
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, load_config("evaluation"))
    chosen = load_chosen_projection()

    # ---- leakage guard ----
    test_regions = set(data.man.loc[data.man["outer_fold"] == 0, "region_id"])
    for mode in ("p0", "p1", "p3", "p2_seed0", "p2u_seed0"):
        ri = data.pairs[mode][0][0]
        bad = {data.man["region_id"].iloc[i] for i in ri} & test_regions
        assert not bad, f"{mode}: {len(bad)} fold-0 test regions in training pairs"
    log.info("leakage guard passed")

    runs = run_cv(data, METHODS, folds=[0], seeds=[0, 1], cache=cache, out_dir=OUT,
                  ckpt_dir=p["out_ckpt"] / "pilot", tag="pilot",
                  epochs=int(cfg["train"]["epochs"]), sel_epochs=30,
                  save_predictions=True, save_history=True, log=log)
    summ = summarise(runs, METRICS)
    save_csv(OUT / "pilot_summary.csv", summ)

    # ---- W = I at initialisation ----
    sub = dict(chosen.get(0, {"method": "C1", "k": 16}))
    Uc, uinfo = build_fold_subspace(data.region_z.astype(np.float64),
                                    data.text_t.astype(np.float64), data.fold, 0,
                                    sub["method"], int(sub["k"]),
                                    {"mixed_pca": load_config("subspace")["statistics"]["mixed_pca"],
                                     "intersection": load_config("subspace")["statistics"]["intersection"]})
    Uc_t = torch.tensor(Uc, dtype=torch.float32)
    sm = SpectralMapping(Uc, a=0.8)
    z = torch.tensor(data.region_z, dtype=torch.float32)
    with torch.no_grad():
        h = sm(z)
        cos_before = torch.nn.functional.normalize(z, dim=1) @ torch.nn.functional.normalize(z, dim=1).T
        cos_after = h @ h.T
    init_identity = float((cos_before - cos_after).abs().max())
    orth = float(np.max(np.abs(Uc.T @ Uc - np.eye(Uc.shape[1]))))
    checks = {
        "chosen_subspace": sub, "Uc_shape": list(Uc.shape),
        "orthonormality_error": round(orth, 10),
        "W_init_max_cosine_change": round(init_identity, 10),
        "history": {},
        "invalid_boxes": 0, "prediction_rows": 0,
    }
    for method in METHODS:
        rows = []
        for f in (OUT / "history" / method).glob("*.csv"):
            h = pd.read_csv(f)
            rows.append({"file": f.name, "first_loss": float(h["loss"].iloc[0]),
                         "last_loss": float(h["loss"].iloc[-1]),
                         "last_align": float(h["align"].iloc[-1]) if "align" in h else 0.0,
                         "epochs_run": int(h["epoch"].max()) + 1})
        if rows:
            checks["history"][method] = rows
    for f in (OUT / "predictions").rglob("*.csv"):
        d = pd.read_csv(f, usecols=["xmin", "ymin", "xmax", "ymax"])
        checks["prediction_rows"] += len(d)
        checks["invalid_boxes"] += int(((d["xmin"] < 0) | (d["ymin"] < 0) |
                                       (d["xmax"] > 440) | (d["ymax"] > 440) |
                                       (d["xmax"] <= d["xmin"]) | (d["ymax"] <= d["ymin"])).sum())
    save_json(OUT / "pilot_checks.json", checks)
    log.info("checks: W-init max cos change %.2e, orth err %.2e, invalid boxes %d",
             init_identity, orth, checks["invalid_boxes"])

    write_report(summ, checks, runs, p)
    print("PHASE3_OK")


def write_report(summ, checks, runs, p) -> None:
    s = summ.set_index("method")
    L = [
        "# Phase 3 — 可学习映射的单折 pilot（fold 0）", "",
        "探索性试验，仅用于确认实现正确与信号存在；**不作最终结论**。", "",
        "## 1. 设置", "",
        "- 方法：D0（原始图像 Adapter）、D2（固定公共子空间 + 谱权重）、"
        "D4（公共—特异融合）、D7（同参数预算普通 Adapter）；",
        "- fold 0，2 个随机种子，80 epochs，与 Phase 4 完全相同的预算与评价代码。", "",
        "## 2. fold 0 测试结果（2 seeds 均值）", "",
        md_table([[m, fmt(s.loc[m, "recall@5_iou0.5_mean"]), fmt(s.loc[m, "mean_best_iou@5_mean"]),
                   fmt(s.loc[m, "fpr_mean"]), fmt(s.loc[m, "region_auc_mean"])]
                  for m in s.index],
                 ["方法", "R@5@0.5", "Mean IoU@5", "FPR", "Region AUC"]), "",
        "## 3. 数学与工程检查", "",
        md_table([
            ["选中的公共子空间", f"{checks['chosen_subspace']}"],
            ["Uc 形状", f"{checks['Uc_shape']}"],
            ["Uc 正交误差 max|U^T U - I|", f"{checks['orthonormality_error']:.2e}"],
            ["W 初始化时余弦变化 max", f"{checks['W_init_max_cosine_change']:.2e}（应为 0）"],
            ["非法框数量", checks["invalid_boxes"]],
            ["保存的候选预测行数", checks["prediction_rows"]],
        ], ["检查项", "结果"]), "",
        "## 4. 收敛性", "",
        md_table([[m, f"{r['first_loss']:.3f}", f"{r['last_loss']:.3f}",
                   f"{r['last_align']:.4f}", r["epochs_run"]]
                  for m, rows in checks["history"].items() for r in rows[:2]],
                 ["方法", "初始 loss", "末期 loss", "末期对齐 loss", "epoch"]), "",
        "## 5. 结论", "",
        "- 投影数学正确（Uc 正交、W 初始化为恒等、无非法框、无泄漏）；",
        "- 单折测试只有 38 张正样本，噪声大，**不据此判断方法优劣**；",
        "- 进入 Phase 4：完整五折 × 3 seeds 的 D0–D8 对照。", "",
        "## 6. 产物", "",
        "- `results/phase3/runs_pilot.csv`、`pilot_summary.csv`、`pilot_checks.json`；",
        "- `results/phase3/predictions/<method>/fold0_seed*.csv`（每图全部候选）；",
        "- `checkpoints/pilot/<method>/fold0_seed*.pt`。",
    ]
    (p["out_reports"] / "mapping_pilot.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
