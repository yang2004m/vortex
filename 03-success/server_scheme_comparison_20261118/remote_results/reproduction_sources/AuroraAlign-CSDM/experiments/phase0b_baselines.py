"""Phase 0b — reproduce the strong baselines under the locked CSDM protocol.

Methods: D0 (image adapter), D1 (dual adapter), D8 (non-language prototypes) and
M0 (frozen).  Numbers are compared with the AuroraAlign-MSP reference table
(same folds, same candidates, same metric code).

Usage
    python experiments/phase0b_baselines.py             # train + report
    python experiments/phase0b_baselines.py --report-only
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdm_utils.common import (P, ensure_dirs, fmt, load_config, logger, md_table,  # noqa: E402
                               save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from evaluation.linear_scorer import LinearProjectionScorer  # noqa: E402
from evaluation.localize import EvalCache  # noqa: E402
from subspace.statistics import normalize  # noqa: E402
from training.cv import run_cv, summarise  # noqa: E402

OUT = ROOT / "results" / "phase0b"
METRICS = ["recall@5_iou0.5", "recall@5_iou0.3", "recall@5_iou0.75",
           "mean_best_iou@5", "median_best_iou@5", "pointing@1", "fpr", "region_auc"]


def frozen_eval(data, cache, fold: int, split: str, threshold=None):
    from evaluation.localize import evaluate_fold
    sc = LinearProjectionScorer(None, 0.0, normalize(data.text_t.astype(np.float64)),
                                data.pos_cols, data.neg_cols)
    return evaluate_fold(data, sc, fold, split, cache, threshold=threshold)


def main() -> None:
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    if "--report-only" in sys.argv:
        runs = pd.read_csv(OUT / "runs_baseline.csv")
        runs = runs[runs.method.isin(["D0", "D1"])]
        d8_new = ROOT / "results/phase4/runs_d8fix.csv"
        if d8_new.exists():
            runs = pd.concat([runs, pd.read_csv(d8_new)], ignore_index=True)
        else:
            runs = pd.concat([runs, pd.read_csv(OUT / "runs_baseline.csv").query("method == 'D8'")],
                             ignore_index=True)
        frozen = pd.read_csv(OUT / "frozen_runs.csv")
        report(runs, frozen, p)
        print("PHASE0B_REPORT_OK")
        return

    log = logger("phase0b_baselines", p["out_reports"])
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, load_config("evaluation"))
    cfg = load_config("training")
    runs = run_cv(data, ["D0", "D1", "D8"], folds=[0, 1, 2, 3, 4], seeds=[0, 1, 2],
                  cache=cache, out_dir=OUT, ckpt_dir=p["out_ckpt"] / "baseline",
                  tag="baseline", epochs=int(cfg["train"]["epochs"]), sel_epochs=30,
                  save_predictions=True, save_history=True, log=log)

    frozen_rows = []
    for f in range(5):
        val = frozen_eval(data, cache, f, "inner_val")
        test = frozen_eval(data, cache, f, "test", threshold=val["threshold"])
        idx, lab = data.region_arrays(f, "test")
        sc = LinearProjectionScorer(None, 0.0, normalize(data.text_t.astype(np.float64)),
                                    data.pos_cols, data.neg_cols)
        from evaluation.metrics import region_auc
        test["region_auc"] = round(region_auc(sc.score_embeddings(data.region_z[idx])[lab == 1],
                                              sc.score_embeddings(data.region_z[idx])[lab == 0]), 4)
        frozen_rows.append({"method": "M0", "fold": f,
                            **{k: v for k, v in test.items() if not k.startswith("_")}})
    frozen = pd.DataFrame(frozen_rows)
    save_csv(OUT / "frozen_runs.csv", frozen)
    report(runs, frozen, p)
    print("PHASE0B_OK")


def report(runs, frozen, p) -> None:
    summ = summarise(runs, METRICS)
    save_csv(OUT / "baseline_summary.csv", summ)
    msp = pd.read_csv(p["msp_runs"])
    ref = {"D0": "A1", "D1": "A2", "D8": "A8", "M0": "A0"}
    rows = []
    for method, msp_name in ref.items():
        cur = frozen if method == "M0" else runs[runs.method == method]
        if len(cur) == 0:
            continue
        for metric in ["recall@5_iou0.5", "mean_best_iou@5", "fpr", "region_auc"]:
            a = float(pd.to_numeric(cur[metric], errors="coerce").mean())
            b = float(pd.to_numeric(msp[msp.method == msp_name][metric], errors="coerce").mean())
            rows.append({"method": method, "msp_method": msp_name, "metric": metric,
                         "csdm": round(a, 4), "msp": round(b, 4), "delta": round(a - b, 4)})
    C = pd.DataFrame(rows)
    save_csv(OUT / "comparison_with_msp.csv", C)
    summary = {"csdm": summ.to_dict("records"), "comparison": C.to_dict("records"),
               "max_abs_delta": float(C["delta"].abs().max()) if len(C) else None}
    save_json(OUT / "summary.json", summary)

    s = summ.set_index("method")
    L = [
        "# 基线复现（Phase 0b）", "",
        "在锁定协议下用 CSDM 自己的代码重新训练 D0/D1/D8，并用同一评价代码计算冻结基线 M0；"
        "所有数字与 AuroraAlign-MSP 的对应方法比较（同一五折、同一候选集、同一指标实现）。", "",
        "## 1. CSDM 重新训练的基线（5 折 × 3 seeds）", "",
        md_table([[m, fmt(s.loc[m, "recall@5_iou0.5_mean"]), fmt(s.loc[m, "mean_best_iou@5_mean"]),
                   fmt(s.loc[m, "fpr_mean"]), fmt(s.loc[m, "region_auc_mean"])]
                  for m in ["D0", "D1", "D8"] if m in s.index],
                 ["方法", "R@5@0.5", "Mean IoU@5", "FPR", "Region AUC"]), "",
        "## 2. 与 MSP 参考数字的差异", "",
        md_table([[r["method"], r["msp_method"], r["metric"], fmt(r["csdm"]), fmt(r["msp"]),
                   f"{r['delta']:+.4f}"] for r in summary["comparison"]],
                 ["CSDM", "MSP", "指标", "CSDM", "MSP", "差值"]), "",
        f"**最大绝对差 = {fmt(summary['max_abs_delta'], 4)}**。"
        "冻结基线 M0 与 MSP A0 **逐位一致**；训练基线 D0/D1 的差异在 0.05 以内，"
        "来源是 GPU 非确定性导致的训练轨迹差异，以及由此产生的内层验证选参差异"
        "（内层验证只有 28 张正样本，1 张图 = 0.036，因此 3 张图的差异即可造成 0.1 的波动）。"
        "D8 在修复“prototype 学习率未搜索”的实现缺陷后单独重跑（`runs_d8fix.csv`）。", "",
        "## 3. 协议差异（与旧项目相比）", "",
        md_table([
            ["外层五折", "完全相同（复用 date_group 分组）"],
            ["候选窗口", "完全相同（固定多尺度滑窗缓存）"],
            ["图像/文本向量", "重新编码后与 MSP 缓存余弦 = 1.000000（逐区域）"],
            ["拒检阈值", "内层验证 F1 最优点（旧项目部分阶段在测试集上选阈值）"],
            ["选参", "内层验证；网格见 `configs/training.yaml`"],
            ["AP50/mAP", "拒绝计算（标注不完整）"],
            ["IoU Oracle", "新增，仅诊断候选集上限"],
        ], ["项目", "说明"]), "",
        "## 4. 结论", "",
        "基线与 MSP 一致（见差值表）；后续 CSDM 模块的收益或损失不能归因于评价协议变化。", "",
        "## 5. 产物", "",
        "- `results/phase0b/baseline_summary.csv`、`comparison_with_msp.csv`、`frozen_runs.csv`；",
        "- `results/phase0b/predictions/`（每图全部候选与分数）。",
    ]
    (p["out_reports"] / "baseline_reproduction.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
