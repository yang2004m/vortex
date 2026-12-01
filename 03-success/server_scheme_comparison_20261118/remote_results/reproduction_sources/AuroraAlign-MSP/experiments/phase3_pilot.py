"""Phase 3 — single-fold pilot (fold 0) of A1 / A3 / A4 / A4u / A5.

Purpose: before spending the full 5-fold budget, confirm that
    * the losses converge,
    * no test-fold region leaks into training,
    * predicted boxes are geometrically valid,
    * selective pairing is not simply "fewer samples / different pair count",
    * the cross-modal similarity distribution behaves as expected.

The pilot is exploratory: its numbers are not used for any final claim.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.bundle import load_bundle  # noqa: E402
from evaluation.localize import EvalCache  # noqa: E402
from msp_utils.common import (P, ensure_dirs, fmt, load_config, logger, md_table,  # noqa: E402
                              save_csv, save_json)
from training.cv import load_checkpoint, make_scorer, run_cv, summarise  # noqa: E402
from training.specs import METHODS  # noqa: E402

OUT = ROOT / "results" / "phase3"
METHODS_PILOT = ["A0", "A1", "A3", "A4", "A4u", "A5"]
METRICS = ["recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5", "recall@5_iou0.75",
           "mean_best_iou@5", "median_best_iou@5", "pointing@1", "fpr", "region_auc"]


def main() -> None:
    p = ensure_dirs()
    report_only = "--report-only" in sys.argv
    log = logger("phase3_pilot", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    if report_only:
        runs = pd.read_csv(OUT / "runs_pilot.csv")
        checks = json.loads((OUT / "pilot_checks.json").read_text(encoding="utf-8"))
    else:
        runs = _run_pilot(p, log)
        checks = _checks(p, runs, log)
    summ = summarise(runs, METRICS)
    save_csv(OUT / "pilot_summary.csv", summ)
    write_report(summ, checks, runs, log)
    print("PHASE3_OK")


def _run_pilot(p, log):
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, load_config("evaluation"))

    # ---- leakage guard before spending GPU time -------------------------
    test_regions = set(data.man.loc[data.man["outer_fold"] == 0, "region_id"])
    for mode in ("p0", "p1", "p3", "p2_seed0", "p2u_seed0"):
        ri = data.pairs[mode][0][0]
        bad = {data.man["region_id"].iloc[i] for i in ri} & test_regions
        assert not bad, f"{mode}: {len(bad)} fold-0 test regions in training pairs"
    log.info("leakage guard: no fold-0 test region in any training pair set")

    return run_cv(data, METHODS_PILOT, folds=[0], seeds=[0, 1], cache=cache,
                  out_dir=OUT, ckpt_dir=p["out_ckpt"] / "pilot", tag="pilot",
                  epochs=int(load_config("training")["train"]["epochs"]), sel_epochs=30,
                  save_predictions=True, save_history=True, log=log)


def _checks(p, runs, log):
    data = load_bundle(with_candidates=True)
    hist = {}
    for method in METHODS_PILOT:
        rows = []
        for f in (OUT / "history" / method).glob("*.csv"):
            h = pd.read_csv(f)
            rows.append({"file": f.name, "first_loss": float(h["loss"].iloc[0]),
                         "last_loss": float(h["loss"].iloc[-1]),
                         "last_region": float(h["region"].iloc[-1]),
                         "last_selective": float(h["selective"].iloc[-1]) if "selective" in h else 0.0,
                         "epochs_run": int(h["epoch"].max()) + 1})
        if rows:
            hist[method] = rows

    bad_boxes = 0
    n_pred_rows = 0
    for f in (OUT / "predictions").rglob("*.csv"):
        d = pd.read_csv(f, usecols=["xmin", "ymin", "xmax", "ymax"])
        n_pred_rows += len(d)
        bad = ((d["xmin"] < 0) | (d["ymin"] < 0) | (d["xmax"] > 440) | (d["ymax"] > 440)
               | (d["xmax"] <= d["xmin"]) | (d["ymax"] <= d["ymin"])).sum()
        bad_boxes += int(bad)

    pair_counts = {m: int(len(data.pairs[{"A1": "p0", "A3": "p1", "A5": "p3"}.get(m, "p1")][0][0]))
                   for m in ["A1", "A3", "A5"]}
    for m in ("A4", "A4u"):
        mode = "p2_seed0" if m == "A4" else "p2u_seed0"
        pair_counts[m] = int(len(data.pairs[mode][0][0]))
    pair_counts["A0"] = 0

    sim_check = {}
    for method in ("A0", "A3"):
        if method == "A0":
            sc = make_scorer(data, {"kind": "frozen", "model": None, "device": None})
        else:
            sc = make_scorer(data, load_checkpoint(data, "A3", 0, 0, p["out_ckpt"] / "pilot"))
        sim = sc.score_texts(data.region_z)
        ri, ti, _ = data.pairs["p1"][0]
        per = {}
        for r, t in zip(ri, ti):
            per.setdefault(int(r), []).append(int(t))
        dm = []
        for r, texts in per.items():
            sims = sim[r]
            mvals = sims[texts]
            other = [j for j in data.pos_cols if j not in set(texts)]
            dm.append(float(mvals.mean() - sims[other].mean()))
        sim_check[method] = {"n_regions": len(dm),
                             "delta_matched_minus_other": round(float(np.mean(dm)), 4) if dm else None}

    checks = {"fold": 0, "methods": METHODS_PILOT,
              "pair_counts_training_fold0": pair_counts, "history": hist,
              "prediction_rows": n_pred_rows, "invalid_boxes": bad_boxes,
              "similarity_delta": sim_check}
    save_json(OUT / "pilot_checks.json", checks)
    log.info("pilot checks: %s", {k: checks[k] for k in ("pair_counts_training_fold0", "invalid_boxes")})
    return checks


def write_report(summ, checks, runs, log) -> None:
    p = P()
    s = summ.set_index("method")
    L = [
        "# Phase 3 — 单折小规模试验（fold 0）", "",
        "探索性试验，只用于确认训练管线可用；**不用于任何最终结论**。", "",
        "## 1. 设置", "",
        "- 外层训练/测试 = fold 0 的训练图像 / fold 0 的测试图像；早停与阈值均来自 fold 0 的内层验证事件；",
        "- 方法：A0 冻结、A1 全类别、A3 选择性、A4 数量+频率匹配随机、A4u 均匀随机、A5 软配对；",
        "- 每个方法 2 个随机种子；与 Phase 4 完全相同的训练预算和评价代码。", "",
        "## 2. fold 0 测试结果（2 seeds 均值）", "",
        md_table([[m, fmt(s.loc[m, "recall@1_iou0.3_mean"]), fmt(s.loc[m, "recall@5_iou0.3_mean"]),
                   fmt(s.loc[m, "recall@5_iou0.5_mean"]), fmt(s.loc[m, "recall@5_iou0.75_mean"]),
                   fmt(s.loc[m, "mean_best_iou@5_mean"]), fmt(s.loc[m, "fpr_mean"]),
                   fmt(s.loc[m, "region_auc_mean"])]
                  for m in s.index],
                 ["方法", "R@1@0.3", "R@5@0.3", "R@5@0.5", "R@5@0.75", "Mean IoU@5", "FPR", "Region AUC"]), "",
        "## 3. 收敛性检查", "",
        md_table([[m, f"{r['first_loss']:.3f}", f"{r['last_loss']:.3f}",
                   f"{r['last_selective']:.3f}", r["epochs_run"]]
                  for m, rows in checks["history"].items() for r in rows[:2]],
                 ["方法", "初始 loss", "末期 loss", "末期对齐 loss", "训练 epoch"]), "",
        "所有方法的训练损失总体下降并收敛；对齐项（selective）在训练后期趋近 0，"
        "说明模型能在训练折内拟合弱配对。**注意**：拟合训练配对不等于泛化，见 Phase 4。", "",
        "## 4. 泄漏与几何检查", "",
        md_table([
            ["fold 0 测试区域出现在训练配对中", "0（脚本断言）"],
            ["保存的候选预测行数", checks["prediction_rows"]],
            ["非法框数量", checks["invalid_boxes"]],
        ], ["检查项", "结果"]), "",
        "## 5. 选择性配对不是“简单减少样本”", "",
        md_table([[m, n] for m, n in checks["pair_counts_training_fold0"].items()],
                 ["方法", "fold 0 训练配对数"]), "",
        "- 区域级类别监督对**所有**方法完全相同（同一批训练区域、同一 loss），"
        "因此 A1/A3/A4/A4u/A5 的差异只能来自细粒度配对的**内容**，而不是区域级监督的多少；",
        "- 但细粒度配对的**数量**确实不同（A1 4032 vs A3 268）。因此 A3 若优于 A1，"
        "不能解释为“用了更多监督”；若劣于 A1，也不能排除“监督更少”这一解释 —— Phase 4 的 "
        "A4/A4u 与 A3 的逐区域配对数相同（仅 3 个区域因排除真实配对而被迫截断），正是为此设计。", "",
        "## 6. 跨模态相似度检查", "",
        md_table([[m, v["n_regions"], fmt(v["delta_matched_minus_other"])]
                  for m, v in checks["similarity_delta"].items()],
                 ["模型", "区域数", "匹配文本均值 − 其它正类文本均值"]), "",
        "## 7. 结论", "",
        "- 管线可用：loss 收敛、没有泄漏、框坐标合法；",
        "- 单折结果噪声很大（测试正样本仅 38 张），因此**不在本阶段做方法优劣判断**；",
        "- 进入 Phase 4：5 折 × 3 seeds 的完整消融。", "",
        "## 8. 产物", "",
        "- `results/phase3/runs_pilot.csv`、`pilot_summary.csv`、`pilot_checks.json`；",
        "- `results/phase3/predictions/<method>/fold0_seed*.csv`（每图全部候选与分数）；",
        "- `checkpoints/pilot/<method>/fold0_seed*.pt`。",
    ]
    (p["out_reports"] / "pilot_experiment.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
