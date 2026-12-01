"""Phase 7 — distillation gate.  No student is trained when Gate 1/2 fail."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecpr_utils.common import P, ensure_dirs, logger, md_table  # noqa: E402


def main():
    p = ensure_dirs()
    log = logger("phase7_distillation", p["out_reports"])
    L = [
        "# 学生蒸馏（Phase 7）", "",
        "**未执行训练。**", "",
        "## 门控依据", "",
        md_table([["Gate 1 教师偏好", "未通过", "知识条件整体 0.694，低于 D8 0.765；困难对 0.688，未超过 D8+0.03"],
                  ["Gate 2 顺序一致性", "未通过", "知识条件 A/B 一致率 0.489，翻转率 0.428"],
                  ["Gate 3 图排序增益", "未通过", "开发集 win-count R@5 0.500 vs D8 0.467，仅 1/30 图差异"],
                  ["Gate 4 强基线增量", "未通过", "BT/BT+D8 均未超过 D8"]],
                 ["Gate", "状态", "证据"]), "",
        "按任务书“只有定位增益得到验证后才开展学生蒸馏”，本项目未训练 "
        "`src/models/student_ranker.py`，因此没有学生 checkpoint、没有学生预测。", "",
        "## 已实现的代码（未运行）", "",
        "- `src/models/student_ranker.py`：2048-d 图像向量 + 6 维证据/分数特征的轻量 pairwise ranker；",
        "- 支持 weighted logistic pairwise loss、tie 权重与 D8 anchor；",
        "- 没有训练，不得报告学生指标。",
    ]
    (p["out_reports"] / "distillation_plan.md").write_text("\n".join(L), encoding="utf-8")
    (p["out_reports"] / "student_ranker.md").write_text("\n".join(L), encoding="utf-8")
    log.info("phase7 skipped: gate not passed")
    print("PHASE7_SKIPPED_GATE")


if __name__ == "__main__":
    main()
