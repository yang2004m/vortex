"""Phase 8 — full cross-validation gate.  Not launched because Gate 1/2 failed."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecpr_utils.common import P, ensure_dirs, fmt, logger, md_table  # noqa: E402


def main():
    p = ensure_dirs()
    log = logger("phase8_full_cv", p["out_reports"])
    M = pd.read_csv(ROOT / "results/phase3/mode_accuracy.csv")
    O = pd.read_csv(ROOT / "results/phase3/order_consistency.csv")
    G = pd.read_csv(ROOT / "results/phase5/graph_ranking_results.csv")
    L = [
        "# 完整五折（Phase 8）", "",
        "**未执行 354 图、5 折、18 边的完整教师标注与图排序。**", "",
        "## 原因", "",
        md_table([["Probe 规模", "60 图 / 4140 次 4B 比较", "已完成"],
                  ["知识条件总体准确率", fmt(M[M['mode'] == 'knowledge'].accuracy.iloc[0]), "低于 D8 0.765"],
                  ["知识条件顺序一致率", fmt(O[O['mode'] == 'knowledge'].consistent.mean()), "Gate 2 未通过"],
                  ["开发集图排序", f"win-count {fmt(G[G.method == 'win_count']['recall@5_iou0.5'].iloc[0])} vs D8 {fmt(G[G.method == 'D8']['recall@5_iou0.5'].iloc[0])}", "无稳定增益"]],
                 ["项目", "结果", "判定"]), "",
        "按任务书阶段门控，不能在 Probe 失败后直接投入全量图排序与五折。"
        "因此没有 full-CV checkpoint、没有 354 图教师输出、没有五折学生结果。", "",
        "## 已有五折证据（借用 D8 固定划分）", "",
        "- D8 五折 R@5@0.5 = 0.4760（Phase 0）；",
        "- Top-10 Oracle 覆盖 = 0.82；",
        "- 这些只是基线/覆盖事实，不是 ECPR 方法的五折结果。",
    ]
    (p["out_reports"] / "full_cv_results.md").write_text("\n".join(L), encoding="utf-8")
    log.info("phase8 skipped: gate not passed")
    print("PHASE8_SKIPPED_GATE")


if __name__ == "__main__":
    main()
