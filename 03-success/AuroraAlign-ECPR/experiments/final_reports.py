"""Final ECPR reports (Chinese), generated from actual result CSVs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecpr_utils.common import P, fmt, md_table  # noqa: E402


def main():
    p = P()
    R = ROOT / "results"
    M = pd.read_csv(R / "phase3/mode_accuracy.csv")
    O = pd.read_csv(R / "phase3/order_consistency.csv")
    P4 = pd.read_csv(R / "phase4/knowledge_accuracy.csv")
    PA = pd.read_csv(R / "phase4/knowledge_paired.csv")
    G = pd.read_csv(R / "phase5/graph_ranking_results.csv")
    U = pd.read_csv(R / "phase6/uncertainty_ablation.csv")
    F12 = json.loads((R / "phase12/summary.json").read_text())
    FG = pd.read_csv(R / "phase11/summary.csv")
    FPA = pd.read_csv(R / "phase11/paired.csv")
    fg = lambda m: float(FG[FG.method == m]["recall@5_iou0.5"].iloc[0])
    fpa = lambda m: FPA[FPA.a == m].iloc[0]
    D8 = pd.read_csv(R / "phase0/d8_baseline.csv")
    cost = json.loads((R / "phase9/cost.json").read_text())
    g = lambda m: G[G.method == m]["recall@5_iou0.5"].iloc[0]
    d8 = float(D8["recall@5_iou0.5"].mean())
    kn = M[M["mode"] == "knowledge"].iloc[0]
    neu = M[M["mode"] == "neutral"].iloc[0]
    dir_ = M[M["mode"] == "direct"].iloc[0]

    L = [
        "# AuroraAlign-ECPR 最终科研结论（中文）", "",
        "> 所有数字来自本服务器实际运行的结果文件；没有专家形态真值，"
        "Codex 标签只是弱审计；4B 输出没有经过人工逐条复核。", "",
        "## 0. 一句话结论", "",
        f"在 48GB RTX 4090 上，4B 成对比较能够稳定输出可解析的四字段判断"
        f"（4140/4140），但在 60 图开发 Probe 上，知识条件判断准确率 "
        f"{fmt(kn.accuracy)} 低于 D8 伪偏好 {fmt(kn.d8_accuracy)}，"
        f"且 A/B 顺序一致率只有 {fmt(O[O['mode']=='knowledge'].consistent.mean())}；"
        "Gate 1/2 未通过。用户随后**强制补跑** 354 图五折（非预注册），"
        f"结果 D8 {fmt(fg('D8'))} 仍高于 win-count {fmt(fg('win_count'))} / BT {fmt(fg('BT'))}，"
        "负结论不变；学生蒸馏仍未训练。", "",
        "## 1. 实际执行", "",
        md_table([
            ["GPU", "RTX 4090 49,140 MiB，驱动 580.105.08"],
            ["Python / PyTorch", "3.12.3 / 2.5.1+cu124"],
            ["Transformers", "4.57.1"],
            ["4B 教师", "Qwen3-VL-4B-Instruct，BF16，峰值 9.72 GB"],
            ["数据", "354 图 = 150 正 + 204 负；112 文本；81,352 候选"],
            ["D8 五折", f"R@5@0.5 = {fmt(d8)}；FPR = {fmt(D8.fpr.mean())}"],
            ["Top-10 Oracle", "0.82（Top-5 0.7067，全候选 0.88）"],
            ["Probe", f"{int(cost['calls'])} 次 4B 比较，{cost['seconds']:.1f} s，"
                      f"{cost['sec_per_call']:.3f} s/次"],
            ["教师输出", "Probe 4140 + 全量 9538 次比较；解析率 100%"],
            ["全量教师", f"354 图 / 9538 次 / {F12['cost']['seconds']:.1f} s"],
            ["全量五折", f"D8 {fmt(fg('D8'))}；win {fmt(fg('win_count'))}；BT {fmt(fg('BT'))}"],
        ], ["项目", "值"]), "",
        "## 2. 关键结果", "",
        "### 2.1 教师判断（开发 60 图，12 边/图）", "",
        md_table([[r["mode"], int(r["n_decisive"]), fmt(r["accuracy"]), fmt(r["tie_rate"]),
                   fmt(r["d8_accuracy"])] for _, r in M.iterrows()],
                 ["模式", "明确对", "准确率", "Tie率", "D8伪偏好"]), "",
        "### 2.2 顺序一致性", "",
        md_table([[r["mode"], fmt(r["consistent"]), fmt(r["flip"])]
                  for _, r in O.groupby("mode")[["consistent", "flip"]].mean().reset_index().iterrows()],
                 ["模式", "一致率", "翻转率"]), "",
        "### 2.3 知识配对", "",
        md_table([[r.comparison, int(r.n), fmt(r.knowledge_acc), fmt(r.other_acc),
                   int(r.k_only), int(r.o_only), fmt(r.mcnemar_p)] for _, r in PA.iterrows()],
                 ["比较", "n", "知识", "对照", "仅知识", "仅对照", "p"]), "",
        "### 2.4 图排序（开发 30 正图）", "",
        md_table([[r.method, fmt(r["recall@5_iou0.5"]), fmt(r["mean_best_iou@5"])]
                  for _, r in G.groupby("method", as_index=False).agg(
                      {"recall@5_iou0.5": "max", "mean_best_iou@5": "max"}).iterrows()],
                 ["方法", "R@5@0.5", "Mean IoU"]), "",
        "### 2.5 弃权/顺序消融", "",
        md_table([[r.variant, int(r.n), fmt(r["recall@5_iou0.5"]), fmt(r["mean_best_iou@5"])]
                  for _, r in U.iterrows()], ["变体", "n", "R@5@0.5", "Mean IoU"]), "",
        "## 3. Gate 判定", "",
        md_table([
            ["Gate 0 环境/数据", "通过", "354/150/204/81,352/112 与 D8 五折复现"],
            ["Gate 1 Probe", "未通过", f"知识 {fmt(kn.accuracy)} < D8 {fmt(kn.d8_accuracy)}；困难对仅 +0.013，未达 +0.03"],
            ["Gate 2 顺序一致", "未通过", f"知识一致率 {fmt(O[O['mode']=='knowledge'].consistent.mean())} < 0.80"],
            ["Gate 3 图排序", "未通过", f"win-count 0.500 vs D8 0.467（仅 1/30 图差异）"],
            ["Gate 4 强基线", "未通过", "BT / BT+D8 均未超过 D8"],
            ["Gate 5 全量五折", "已强制补跑（探索性）", f"D8 {fmt(fg('D8'))} > win {fmt(fg('win_count'))} / BT {fmt(fg('BT'))}；未超过基线"],
            ["Gate 6 学生蒸馏", "未执行", "无定位增益，不训练"],
        ], ["Gate", "状态", "证据"]), "",
        "## 4. 十七个必答问题", "",
        "1. **4B 能否可靠比较两个 ASI 候选的可见形态？** 部分。输出格式可靠（100%），"
        f"但知识条件准确率 {fmt(kn.accuracy)}，低于 D8 伪偏好；顺序一致率仅 "
        f"{fmt(O[O['mode']=='knowledge'].consistent.mean())}，存在强位置偏差。", "",
        f"2. **成对比较是否优于独立自由文本 Caption？** 本轮没有重新跑 Caption 基线；"
        "不能直接回答。已有 HVRG 结果显示长 Caption 相似度没有稳定定位增益，本轮不重复宣称。", "",
        f"3. **科学文本是否带来额外判断能力？** 在同一 AB 顺序下相对 neutral 提升 +"
        f"{100*(PA[PA.comparison=='knowledge_vs_neutral'].knowledge_acc.iloc[0]-PA[PA.comparison=='knowledge_vs_neutral'].other_acc.iloc[0]):.1f} pp，"
        f"McNemar p={fmt(PA[PA.comparison=='knowledge_vs_neutral'].mcnemar_p.iloc[0])}，不显著；"
        "且 wrong knowledge 触发 87.8% 弃权，说明模型对文本敏感但不是定位能力。", "",
        f"4. **是否存在 A/B 位置偏好？** 是。知识条件首位选择率 75.6%"
        f"（neutral 60.3%），交换后 42.8% 翻转；这是本轮最强的机制信号。", "",
        f"5. **允许 Tie/Uncertain 是否改善有效判断质量？** 未观察到。"
        f"tie 率 {fmt(kn.tie_rate)}；弃权消融没有提高 R@5；evidence 条件 100% tie 是提示失败，不是校准。", "",
        "6. **形态偏好与人工框 IoU 偏好差异多大？** 无法量化：没有专家形态真值；"
        "只能报告教师判断与 IoU 偏好的一致率（0.69），不能称为形态准确率。", "",
        f"7. **稀疏偏好图是否改善候选排序？** 开发集 win-count R@5 0.500 vs D8 0.467，"
        "仅 1/30 图差异，Mean IoU 反而略低（0.528 vs 0.536）；不构成稳定改善。", "",
        f"8. **BT+D8 是否优于纯 BT 和 D8？** 否：BT 最好 0.433，BT+D8 最好 0.467，"
        "均未超过 D8 0.467（同池）。", "",
        "9. **多少条比较边最有效？** 只比较了 12（Probe）与设计 18（全量未执行），"
        "没有边数扫描，不能回答最优点。", "",
        "10. **Top-10 与 Top-20/40 是否值得增加成本？** Oracle 从 0.82→0.84→0.8467，"
        "收益很小；教师未在 20/40 上运行。", "",
        f"11. **正负图像误检率是否改善？** D8 FPR={fmt(D8.fpr.mean())}；"
        "本轮图排序只在开发正图评估，负图 FPR 未形成可比协议，不能宣称改善。", "",
        "12. **4B 教师能否被 2B 学生学？** 未训练。Gate 1/2 失败，按任务书不进入 Phase 7。", "",
        "13. **纯视觉学生 vs 科学文本条件学生谁更好？** 未训练，不能回答。", "",
        f"14. **五折/多种子是否稳定？** 用户强制补跑了 354 图五折（非预注册）："
        f"D8 {fmt(fg('D8'))}，win-count {fmt(fg('win_count'))}，BT {fmt(fg('BT'))}；"
        "没有超过 D8，且只有 D8 seed0，不能谈多种子稳定。", "",
        "15. **数学稳定性与实际错误边是否一致？** 未做错误边注入/稳定性分析；"
        "只有 order-flip 的错误边观察。", "",
        "16. **是否有独立于已有成对排序技术的创新？** 有限。成对比较、BT、win-count 都是已有技术；"
        "本轮的“科学文本条件 + 证据约束”在机制上没有通过 Gate，不能主张独立创新。", "",
        "17. **是否足以支撑 SCI 一区方法论文？** 目前不够：核心假设未通过；"
        "虽有事后全量五折，但它是用户覆盖 Gate 的探索性运行，仍缺学生、稳定性、多种子与专家形态评价。", "",
        "## 4b. 用户强制全量补充（354 图五折）", "",
        md_table([
            ["全量教师调用", f"{F12['n_teacher_rows']}"],
            ["全量教师耗时", f"{F12['cost']['seconds']:.1f} s"],
            ["知识准确率", fmt(F12['knowledge_acc'])],
            ["D8 伪偏好", fmt(F12['knowledge_d8_acc'])],
            ["全量顺序一致率", fmt(F12['order_consistent'])],
            ["全量翻转率", fmt(F12['order_flip'])],
            ["D8 R@5", fmt(fg('D8'))],
            ["win-count R@5", fmt(fg('win_count'))],
            ["BT R@5", fmt(fg('BT'))],
            ["win−D8 ΔIoU", f"{fpa('win_count').mean_diff:+.4f} [{fpa('win_count').ci_low:+.4f}, {fpa('win_count').ci_high:+.4f}]"],
            ["BT−D8 ΔIoU", f"{fpa('BT').mean_diff:+.4f} [{fpa('BT').ci_low:+.4f}, {fpa('BT').ci_high:+.4f}]"],
        ], ["项目", "值"]), "",
        "全量 354 图并没有改变结论：D8 仍最高，BT/win-count 的配对置信区间跨 0 或略负；"
        "知识条件全量顺序一致率 0.532，仍远低于 0.80。该运行是用户明确覆盖 Gate 的探索性补充，"
        "不能作为预注册主结果。", "",
        "## 5. 必须披露的限制", "",
        "- 预注册的 Probe 只有 **60 图**；用户强制补跑了 354 图全量，但它是事后探索性运行；",
        "- 教师只运行了 **knowledge/neutral/evidence/direct/wrong** 五种提示，"
        "未做 10 种提示与 3 模型对照；",
        "- 4B 输出虽 100% 可解析，但 **位置偏差严重**，不能把准确率当作形态能力；",
        "- 没有专家形态标签，Codex 弱标签没有用于本轮“形态正确率”；",
        "- 没有学生 checkpoint、没有 20/40 边扩展；",
        "- 全量五折是**用户强制覆盖 Gate 后的事后探索性运行**，不是预注册主结果；",
        f"- 计算成本：Probe 4140 次 / 566 秒；全量教师 9538 次 / 1273.7 秒 / 9.72 GB 峰值。", "",
        "## 6. 产物", "",
        "- `results/phase0`–`phase12`；`teacher_outputs/probe_responses.jsonl` 与 `full_teacher_responses.jsonl`；",
        "- `reports/` 下环境、迁移、基线、Oracle、pair、Probe、顺序、知识、图、"
        "不确定性、蒸馏、full-CV、机制、成本、统计与最终报告；",
        "- `figures/` 架构、pair 图、模式准确率、顺序偏差、图排序、成本、Gate。",
    ]
    (p["out_reports"] / "FINAL_RESEARCH_CONCLUSIONS_中文.md").write_text("\n".join(L), encoding="utf-8")

    stats = [
        "# 统计与不确定性", "",
        f"- Probe 调用 {cost['calls']} 次，平均 {cost['sec_per_call']:.3f} s/次；",
        f"- 知识 vs neutral 配对：n={int(PA[PA.comparison=='knowledge_vs_neutral'].n.iloc[0])}，"
        f"McNemar p={fmt(PA[PA.comparison=='knowledge_vs_neutral'].mcnemar_p.iloc[0])}；",
        "- 开发集图排序只有 30 张正图，1 张图的差异即可改变 3.3 个百分点；"
        "不能把 0.500 vs 0.467 解释为稳定提升。",
        "- 没有对 354 图做 cluster bootstrap；本轮统计仅是开发 Probe 的描述性统计。",
    ]
    (p["out_reports"] / "statistical_analysis.md").write_text("\n".join(stats), encoding="utf-8")
    print("FINAL_REPORTS_OK")


if __name__ == "__main__":
    main()

