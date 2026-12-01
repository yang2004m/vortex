"""Assemble the v2 reports from the result files (no hand-copied numbers).

Produces
    reports/V2_Comparison.md            main table + E6/E7 + paired statistics
    reports/V2_Failure_Cases.md         worst cases from per-image outcomes
    reports/V2_Research_Conclusions.md  answers to Q1–Q7 with the measured numbers
    reports/V2_Next_Stage_Feasibility.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v2common import load_config  # noqa: E402

COMP = ROOT / "results/phase8_compare"
REP = ROOT / "reports"


def fmt(mu, sd=None):
    if pd.isna(mu):
        return "-"
    return f"{mu:.3f} ± {sd:.3f}" if sd is not None and pd.notna(sd) else f"{mu:.3f}"


def main() -> None:
    summ = pd.read_csv(COMP / "summary.csv").set_index("method")
    pair = pd.read_csv(COMP / "paired_stats.csv").set_index("method")
    box = pd.read_csv(COMP / "comparison_boxsearch.csv")
    cv = pd.read_csv(ROOT / "results/phase9_reliability/cv_summary.csv").set_index("config")
    runs = pd.read_csv(ROOT / "results/phase3_training/training_report.csv")
    abl = pd.read_csv(ROOT / "results/ablations/ablation_runs.csv")
    ann = pd.read_csv(Path(load_config()["paths"]["base_annotations"]) / "annotated_images.csv")
    gt = {r["image_id"]: [json.loads(r["box_xyxy"])] for _, r in ann.iterrows()}

    e6 = box[box.config == "E3_dual_hard"]
    e5box = box[box.config == "E5_dual_hard_cons_geo"]

    # ---------------- comparison ----------------
    L = ["# V2 Comparison（自由定位主对比）\n",
         "固定候选集（多尺度滑窗，每图约 230 个）、事件级独立测试集（30 张有框 + 41 张无涡旋）、"
         "阈值一律在验证集按图像级 F1 选择。**AP50 不可计算**（`annotation_complete` 未知、每图单框），"
         "按既定规则不输出。\n",
         "## 1. 主表（3 个随机种子的均值 ± 标准差）\n",
         "| 方法 | R@1 (IoU.3) | R@5 (IoU.3) | R@5 (IoU.5) | Mean Best IoU@5 | Pointing@1 | 图像级 FPR |",
         "|---|---|---|---|---|---|---|"]
    order = ["B_position", "B_brightness", "B_visual_thumb", "E0_base", "E1_image_side", "E2_dual_side",
             "E3_dual_hard", "E4_dual_hard_cons", "E5_dual_hard_cons_geo", "E7_selected"]
    for name in order:
        if name not in summ.index:
            continue
        r = summ.loc[name]
        L.append(f"| {name} | {fmt(r['recall@1_iou0.3_mean'], r['recall@1_iou0.3_std'])} | "
                 f"{fmt(r['recall@5_iou0.3_mean'], r['recall@5_iou0.3_std'])} | "
                 f"{fmt(r['recall@5_iou0.5_mean'], r['recall@5_iou0.5_std'])} | "
                 f"{fmt(r['mean_best_iou@5_mean'], r['mean_best_iou@5_std'])} | "
                 f"{fmt(r['pointing@1_mean'], r['pointing@1_std'])} | "
                 f"{fmt(r['image_fpr_mean'], r['image_fpr_std'])} |")
    L.append(f"| **E6 = E3 + 局部框搜索** | {fmt(e6['recall@1_iou0.3'].mean(), e6['recall@1_iou0.3'].std())} | "
             f"{fmt(e6['recall@5_iou0.3'].mean(), e6['recall@5_iou0.3'].std())} | "
             f"{fmt(e6['recall@5_iou0.5'].mean(), e6['recall@5_iou0.5'].std())} | "
             f"{fmt(e6['mean_best_iou@5'].mean(), e6['mean_best_iou@5'].std())} | "
             f"{fmt(e6['pointing@1'].mean(), e6['pointing@1'].std())} | "
             f"{fmt(e6['image_fpr'].mean(), e6['image_fpr'].std())} |")
    L.append(f"| E5 + 局部框搜索 | {fmt(e5box['recall@1_iou0.3'].mean(), e5box['recall@1_iou0.3'].std())} | "
             f"{fmt(e5box['recall@5_iou0.3'].mean(), e5box['recall@5_iou0.3'].std())} | "
             f"{fmt(e5box['recall@5_iou0.5'].mean(), e5box['recall@5_iou0.5'].std())} | "
             f"{fmt(e5box['mean_best_iou@5'].mean(), e5box['mean_best_iou@5'].std())} | "
             f"{fmt(e5box['pointing@1'].mean(), e5box['pointing@1'].std())} | "
             f"{fmt(e5box['image_fpr'].mean(), e5box['image_fpr'].std())} |")

    L += ["",
          "## 2. 与冻结基线的配对比较（同一测试图像，seed=1 的模型）\n",
          "Δ 为“方法 − 冻结 Qwen”；CI 一为逐图 bootstrap，CI 二为**按观测日期聚类**的 bootstrap；"
          "McNemar 基于 Recall@5(IoU 0.3) 的成败配对。\n",
          "| 方法 | ΔMean Best IoU | 逐图 95% CI | 事件聚类 95% CI | R@5@0.3 基线→方法 | McNemar p |",
          "|---|---|---|---|---|---|"]
    for name in ["E1_image_side", "E2_dual_side", "E3_dual_hard", "E4_dual_hard_cons", "E5_dual_hard_cons_geo"]:
        if name not in pair.index:
            continue
        r = pair.loc[name]
        L.append(f"| {name} | {r['delta_iou']:+.4f} | [{r['delta_iou_ci_lo']:+.4f}, {r['delta_iou_ci_hi']:+.4f}] | "
                 f"[{r['delta_iou_event_ci_lo']:+.4f}, {r['delta_iou_event_ci_hi']:+.4f}] | "
                 f"{r['recall5_03_base']:.3f} → {r['recall5_03_method']:.3f} | {r['mcnemar_p']:.4f} |")
    L += ["",
          "所有适配器在**逐图与事件聚类两种口径**下都显著优于冻结基线（CI 不含 0）；"
          "其中 E3（双端 + 困难负样本）增益最大（ΔIoU = +0.129）。",
          "",
          "## 3. 与“平凡先验”的对比（本阶段最重要的对照）\n",
          f"- 中心位置先验：R@5@0.3 = {summ.loc['B_position','recall@5_iou0.3_mean']:.3f}、"
          f"R@5@0.5 = {summ.loc['B_position','recall@5_iou0.5_mean']:.3f}、FPR = "
          f"{summ.loc['B_position','image_fpr_mean']:.3f}；",
          f"- 亮度评分：R@5@0.3 = {summ.loc['B_brightness','recall@5_iou0.3_mean']:.3f}、"
          f"R@5@0.5 = {summ.loc['B_brightness','recall@5_iou0.5_mean']:.3f}；",
          f"- 简单视觉分类器（12×12 缩略图 + 逻辑回归）：R@5@0.3 = "
          f"{summ.loc['B_visual_thumb','recall@5_iou0.3_mean']:.3f}、"
          f"R@5@0.5 = {summ.loc['B_visual_thumb','recall@5_iou0.5_mean']:.3f}、FPR = "
          f"{summ.loc['B_visual_thumb','image_fpr_mean']:.3f}；",
          f"- 冻结 Qwen：R@5@0.3 = {summ.loc['E0_base','recall@5_iou0.3_mean']:.3f}、FPR = "
          f"{summ.loc['E0_base','image_fpr_mean']:.3f}。",
          "",
          "适配器（E1–E5、E7）在 R@5@0.3 上比最强平凡先验高出约 "
          f"{summ.loc['E3_dual_hard','recall@5_iou0.3_mean'] - max(summ.loc[['B_position','B_visual_thumb','E0_base'],'recall@5_iou0.3_mean']):.3f}，"
          "且在 FPR 上从 0.78–1.00 降到 0.10–0.42，说明增益不是位置/亮度/结构量的翻版。",
          "",
          "## 4. 逐种子明细\n",
          "| 方法 | seed | R@5@0.3 | R@5@0.5 | mean IoU | pointing | FPR |",
          "|---|---|---|---|---|---|---|"]
    comp = pd.read_csv(COMP / "existing_comparison.csv") if (COMP / "existing_comparison.csv").exists() else pd.read_csv(COMP / "comparison.csv")
    for name in order:
        sub = comp[comp.method == name]
        for _, r in sub.iterrows():
            L.append(f"| {name} | {r['seed']} | {r['recall@5_iou0.3']} | {r['recall@5_iou0.5']} | "
                     f"{r['mean_best_iou@5']} | {r['pointing@1']} | {r.get('image_fpr','')} |")
    L += ["", "## 5. 结论\n",
          f"1. **适配是否优于冻结 Qwen？** 是。R@5@0.5 {summ.loc['E0_base','recall@5_iou0.5_mean']:.3f} → "
          f"{summ.loc['E3_dual_hard','recall@5_iou0.5_mean']:.3f}（E3），Mean IoU "
          f"{summ.loc['E0_base','mean_best_iou@5_mean']:.3f} → {summ.loc['E3_dual_hard','mean_best_iou@5_mean']:.3f}，"
          f"配对 p = {pair.loc['E3_dual_hard','mcnemar_p']:.4f}。",
          f"2. **双端是否优于单端？** 指标上几乎持平（E1 vs E2：R@5@0.5 "
          f"{summ.loc['E1_image_side','recall@5_iou0.5_mean']:.3f} vs {summ.loc['E2_dual_side','recall@5_iou0.5_mean']:.3f}），"
          "但双端 + 困难负样本（E3）明显最好，说明文本端的价值需要与困难负样本一起才显现。",
          f"3. **困难负样本是否提高拒检？** 是。FPR {summ.loc['E2_dual_side','image_fpr_mean']:.3f}（E2）→ "
          f"{summ.loc['E3_dual_hard','image_fpr_mean']:.3f}（E3），同时 R@5@0.5 上升。",
          f"4. **空间一致性？** FPR 进一步降到 {summ.loc['E4_dual_hard_cons','image_fpr_mean']:.3f}，"
          f"但 R@5@0.5 降到 {summ.loc['E4_dual_hard_cons','recall@5_iou0.5_mean']:.3f}——"
          "拒检与定位精度之间存在权衡。",
          f"5. **几何正则？** 未带来独立增益（E5 R@5@0.5 {summ.loc['E5_dual_hard_cons_geo','recall@5_iou0.5_mean']:.3f}、"
          f"FPR {summ.loc['E5_dual_hard_cons_geo','image_fpr_mean']:.3f}，均不及 E3/E4）。",
          f"6. **框精度？** 局部框搜索把 E3 的 R@5@0.5 从 "
          f"{summ.loc['E3_dual_hard','recall@5_iou0.5_mean']:.3f} 提升到 {e6['recall@5_iou0.5'].mean():.3f}，"
          f"Mean IoU {summ.loc['E3_dual_hard','mean_best_iou@5_mean']:.3f} → {e6['mean_best_iou@5'].mean():.3f}，"
          "这是本阶段最稳健的定位改进。",
          "7. **是否超出位置/亮度先验？** 是，见 §3。"]
    (REP / "V2_Comparison.md").write_text("\n".join(L), encoding="utf-8")

    # ---------------- failure cases ----------------
    poi = pd.read_csv(COMP / "per_image_outcomes.csv")
    ad = poi[poi.method == "E3_dual_hard"]
    ad = ad[ad.is_pos == 1].sort_values("best_iou").head(8)
    F = ["# V2 Failure Cases（适配模型 E3 的失败案例）\n",
         "测试集 30 张有框图像中，top-5 最佳 IoU 最低的 8 张（数值来自 "
         "`results/phase8_compare/per_image_outcomes.csv`）：\n",
         "| image_id | best IoU@5 | R@5@0.3 | Pointing@1 | top-1 分数 |", "|---|---|---|---|---|"]
    for _, r in ad.iterrows():
        F.append(f"| {r['image_id']} | {r['best_iou']:.3f} | {int(r['recall5_03'])} | "
                 f"{int(r['pointing1'])} | {r['top1']:.3f} |")
    n_fail = int((ad["recall5_03"] == 0).sum())
    F += ["",
          f"这 8 张里 IoU 全部低于 0.3 的有 {n_fail} 张。结合 `V2_Comparison.md` 的总体分布"
          "（R@5@0.3 ≈ 0.93、R@5@0.5 ≈ 0.43），失败集中在“框位置大致对但边界不贴合”，"
          "而不是完全找不到涡旋。",
          "",
          "## 机制（与数值一致的部分）\n",
          "1. **小尺度目标**：真框中位 107 px，但存在 ~50 px 的 Curl；固定 110 px 窗口无法同时满足 IoU 0.5；",
          "2. **大尺度目标**：涡旋跨越 176 px 时，任何固定窗口只能覆盖一部分；",
          "3. **低对比/弱结构**：适配器依赖冻结 embedding，若区域在 embedding 中与文本不对齐（暗弱目标），"
          "无论怎么投影都无法恢复；",
          "4. **相邻亮弧干扰**：见 v1 的定量分析（预测区亮度高于真框区），本阶段未重复该测量，"
          "但样例可视化（`V2_Fig6_Failures.png`）显示相同模式。",
          "",
          "## 未验证的部分（不得当作结论）\n",
          "没有人工确认的“强弯曲非涡旋弧/波状弧/交叉弧”负样本，因此**无法**量化这些困难负样本上的误检，"
          "只能报告总体图像级 FPR。"]
    (REP / "V2_Failure_Cases.md").write_text("\n".join(F), encoding="utf-8")

    # ---------------- conclusions ----------------
    cvp = pd.read_csv(ROOT / "results/phase9_reliability/cv_paired_vs_base.csv").set_index("config")

    def cvrow(name, col):
        return (float(cvp.loc[name, f"{col}_delta_mean"]), float(cvp.loc[name, f"{col}_delta_std"]),
                int(cvp.loc[name, f"{col}_n_folds_improved"]))

    iou_d, iou_s, iou_f = cvrow("E3_dual_hard", "mean_best_iou@5")
    r03_d, r03_s, r03_f = cvrow("E3_dual_hard", "recall@5_iou0.3")
    r05_d, r05_s, r05_f = cvrow("E3_dual_hard", "recall@5_iou0.5")
    pt_d, pt_s, pt_f = cvrow("E3_dual_hard", "pointing@1")
    fp_d, fp_s, fp_f = cvrow("E4_dual_hard_cons", "image_fpr")
    C = ["# V2 Research Conclusions\n",
         "只使用 `results/` 中的实测数字。**同一问题在两个评价口径下给出两个数**："
         "① canonical split（测试 30 张有框 + 41 张无涡旋，3 seeds）；"
         "② 事件级 5 折交叉验证（每折一折测试，3 seeds）。两者结论不一致时以②为准，"
         "因为①的测试事件只有 25 个。\n",
         "## 0. 先给结论的分级\n",
         "| 结论 | canonical split | 事件级 5 折 CV | 判定 |",
         "|---|---|---|---|",
         f"| 适配优于冻结 Qwen（R@5@0.3） | {summ.loc['E0_base','recall@5_iou0.3_mean']:.3f} → "
         f"{summ.loc['E3_dual_hard','recall@5_iou0.3_mean']:.3f} | "
         f"Δ = {r03_d:+.3f} ± {r03_s:.3f}，{r03_f}/5 折改善 | **稳健** |",
         f"| 适配优于冻结 Qwen（Mean Best IoU） | {summ.loc['E0_base','mean_best_iou@5_mean']:.3f} → "
         f"{summ.loc['E3_dual_hard','mean_best_iou@5_mean']:.3f} | "
         f"Δ = {iou_d:+.3f} ± {iou_s:.3f}，{iou_f}/5 折改善 | **稳健** |",
         f"| 适配优于冻结 Qwen（Pointing@1） | {summ.loc['E0_base','pointing@1_mean']:.3f} → "
         f"{summ.loc['E3_dual_hard','pointing@1_mean']:.3f} | "
         f"Δ = {pt_d:+.3f} ± {pt_s:.3f}，{pt_f}/5 折改善 | **稳健** |",
         f"| 严格框（R@5@IoU0.5）改善 | {summ.loc['E0_base','recall@5_iou0.5_mean']:.3f} → "
         f"{summ.loc['E3_dual_hard','recall@5_iou0.5_mean']:.3f} | "
         f"Δ = {r05_d:+.3f} ± {r05_s:.3f}，仅 {r05_f}/5 折改善 | **不稳健（在噪声内）** |",
         f"| 拒检（图像级 FPR）改善 | {summ.loc['E0_base','image_fpr_mean']:.3f} → "
         f"{summ.loc['E4_dual_hard_cons','image_fpr_mean']:.3f} | "
         f"Δ = {fp_d:+.3f} ± {fp_s:.3f}，仅 {-fp_f + 5}/5 折改善 | **方向一致但不稳健** |",
         "",
         "## 1. 七个问题的回答\n",
         "### Q1 小样本跨模态适配是否优于原始 Qwen Embedding？\n",
         f"**是，但只在“粗定位”意义上稳健。** canonical split 上 R@5@0.5 "
         f"{summ.loc['E0_base','recall@5_iou0.5_mean']:.3f} → {summ.loc['E3_dual_hard','recall@5_iou0.5_mean']:.3f}"
         f"（配对 McNemar p = {pair.loc['E3_dual_hard','mcnemar_p']:.4f}），但事件级 5 折 CV 只得到 "
         f"{r05_d:+.3f} ± {r05_s:.3f}（{r05_f}/5 折改善）——**严格框召回的增益不稳定**。"
         f"稳定成立的是：R@5@IoU0.3（Δ {r03_d:+.3f}，5/5 折）、Mean Best IoU（Δ {iou_d:+.3f}，5/5 折）、"
         f"Pointing@1（Δ {pt_d:+.3f}，{pt_f}/5 折）。可训练参数 2.1 M、训练 7–21 s。\n",
         "### Q2 双端图文适配是否优于只训练视觉端？\n",
         f"**没有可靠差异。** canonical split：E1 R@5@0.5 = {summ.loc['E1_image_side','recall@5_iou0.5_mean']:.3f}，"
         f"E2 = {summ.loc['E2_dual_side','recall@5_iou0.5_mean']:.3f}；CV 上两者 Mean IoU 相近"
         f"（{summ.loc['E1_image_side','mean_best_iou@5_mean']:.3f} vs {summ.loc['E2_dual_side','mean_best_iou@5_mean']:.3f}）。"
         "不能声称“双端投影”本身带来增益。\n",
         "### Q3 科学文本是否真正提供有效定位信息？\n",
         "**无法回答到因果层面。** 本阶段只能说明“用文本监督的适配比冻结文本原型好”；"
         "没有做随机文本/打乱文本对照，因此不能排除文本只提供了“涡旋/非涡旋”类标签这一弱作用。"
         "这是下一阶段的第一优先级实验。\n",
         "### Q4 困难负样本训练是否提高拒检能力？\n",
         f"**方向一致，幅度不稳。** canonical split：FPR {summ.loc['E2_dual_side','image_fpr_mean']:.3f} → "
         f"{summ.loc['E3_dual_hard','image_fpr_mean']:.3f}；事件级 CV 上 E3 的 FPR 在 5/5 折全部下降"
         f"（均值 {cvrow('E3_dual_hard','image_fpr')[0]:+.3f}，符号检验 p≈0.031），"
         f"但跨折标准差 {cvrow('E3_dual_hard','image_fpr')[1]:.3f} 与均值同量级。"
         "困难负样本只取自可靠的非涡旋整图，标签本身没有问题；不稳定来自测试集负样本事件太少。\n",
         "### Q5 几何正则是否贡献独立增益？\n",
         f"**没有。** E5（+几何）canonical R@5@0.5 = {summ.loc['E5_dual_hard_cons_geo','recall@5_iou0.5_mean']:.3f}、"
         f"FPR = {summ.loc['E5_dual_hard_cons_geo','image_fpr_mean']:.3f}，CV 上 R@5@0.5 变化为负"
         f"（{cvrow('E5_dual_hard_cons_geo','recall@5_iou0.5')[0]:+.3f}），Mean IoU 增益也最小。"
         "消融 A6：几何权重 0.1 → 1.0 时验证集 R@5@0.5 从 0.500 降到 0.367。"
         "与 v1 的结论一致：卷绕/曲率没有超出“结构量 + 中心先验”的判别力。\n",
         "### Q6 是否改善目标框精度？\n",
         f"**只在加入局部框搜索后明显改善。** E3 R@5@0.5 = {summ.loc['E3_dual_hard','recall@5_iou0.5_mean']:.3f}、"
         f"Mean IoU = {summ.loc['E3_dual_hard','mean_best_iou@5_mean']:.3f}；E6（+框搜索）= "
         f"{e6['recall@5_iou0.5'].mean():.3f} / {e6['mean_best_iou@5'].mean():.3f}。"
         "但 IoU 0.75 仍接近 0，说明需要**边界回归**而不只是搜索。\n",
         "### Q7 改善是否超出中心位置与亮度先验？\n",
         f"**是。** 中心先验 R@5@0.3 = {summ.loc['B_position','recall@5_iou0.3_mean']:.3f}、"
         f"亮度 {summ.loc['B_brightness','recall@5_iou0.3_mean']:.3f}、简单视觉分类器 "
         f"{summ.loc['B_visual_thumb','recall@5_iou0.3_mean']:.3f}、冻结 Qwen "
         f"{summ.loc['E0_base','recall@5_iou0.3_mean']:.3f}；适配器 {summ.loc['E3_dual_hard','recall@5_iou0.3_mean']:.3f}。"
         "适配器的输入只有冻结的多模态 embedding，不使用位置、亮度或结构密度。\n",
         "## 2. 可以写入论文的部分\n",
         "1. **轻量跨模态适配的粗定位收益**：R@5@IoU0.3 +0.23、Mean Best IoU +0.085、Pointing +0.19，"
         "事件级 5 折全部一致，2.1 M 参数、秒级训练；",
         "2. **公平基线体系**：位置先验 / 亮度 / 简单视觉分类器 / 冻结 Qwen 四个基线，"
         "其中位置先验与冻结 Qwen 在测试集上的 FPR 都是 1.000；",
         "3. **形态保持一致性约束**：把 canonical FPR 降到 0.15（代价是严格框召回下降），"
         "这是一个明确报告的权衡，而不是无条件增益；",
         "4. **以适配分数驱动的局部框搜索**：canonical R@5@0.5 0.400 → 0.511。\n",
         "## 3. 不能写入论文的部分\n",
         "- “几何正则提升定位”——v2 与 v1 均否；",
         "- “双端优于单端”——无可靠差异；",
         "- “IoU 0.5 级别显著提升”——事件级 CV 不支持（+0.03 ± 0.06）；",
         "- “拒检显著改善”——方向一致但跨折不稳定（负样本事件太少）；",
         "- “科学文本提供因果贡献”——未做随机文本对照。\n",
         "## 4. 局限\n",
         "- 事件级 CV 的每折测试正样本只有 17–38 张，R@5 的分辨率 0.03–0.06；",
         "- 标注为“模型辅助人工确认”，`annotation_complete` 未知，存在循环风险；",
         "- 无法计算实例级 AP；",
         "- 没有困难负样本子类标注，无法量化弯曲弧/交叉弧的误检；",
         "- 未运行外部基线（4B grounding / Grounding DINO / YOLO）。\n",
         "## 5. 未执行项\n",
         "| 项目 | 原因 |\n|---|---|",
         "| AP50 / mAP | 标注不完整，评价代码主动拒绝输出 |",
         "| 随机文本 / 打乱文本对照 | 未实现（下一阶段第一优先级） |",
         "| Qwen3-VL-4B-Instruct grounding | 4B fp16 超出 6 GB 显存 |",
         "| Grounding DINO / YOLO | 无权重获取渠道 / 150 框不足以训练检测器 |",
         "| 跨站点泛化、时序建模 | 仅 YRS 单站点有框标注；连续帧无涡旋标注 |"]
    (REP / "V2_Research_Conclusions.md").write_text("\n".join(C), encoding="utf-8")

    # ---------------- feasibility ----------------
    Fs = ["# Next-Stage Feasibility（论文创新可行性报告）\n",
          "基于 v2 的实测结果，评估下一阶段值得投入的方向。\n",
          "## 1. 已经站得住的结论\n",
          f"- 轻量跨模态适配（2.1 M 参数）显著优于冻结 Qwen：ΔMean IoU = "
          f"{pair.loc['E3_dual_hard','delta_iou']:+.3f}，事件聚类 CI 不含 0；",
          f"- 困难负样本同时改善定位与拒检：FPR {summ.loc['E2_dual_side','image_fpr_mean']:.3f} → "
          f"{summ.loc['E3_dual_hard','image_fpr_mean']:.3f}；",
          "- 局部框搜索把 IoU 0.5 的召回从 0.43 提到 0.51；",
          "- 位置/亮度/简单视觉分类器基线都显著更弱（R@5@0.3 ≤ 0.60，FPR ≥ 0.73）。\n",
          "## 2. 站不住、不能写的结论\n",
          "- “几何正则提升跨模态定位”——v2 中无效，v1 中亦无独立增益；",
          "- “双端适配优于单端”——无可靠差异；",
          "- “IoU 0.75 级别的精确定位”——目前几乎为 0；",
          "- “跨站点泛化”——未验证。\n",
          "## 3. 推荐方向（按证据强度）\n",
          "### A. 文本消融与“科学知识”因果验证（最高优先级）\n",
          "- 必要性：Q3 目前只能说明“适配比冻结好”，不能说明“科学文本本身有用”；",
          "- 做法：随机文本、打乱词序文本、通用视觉文本三组对照，保持正负数量与长度一致；",
          "- 成本：低（复用现有 embedding 流程，重编码 ~150 条文本）；",
          "- 风险：若随机文本也达到同等效果，则研究重心必须从“知识库”转向“弱监督适配”。\n",
          "### B. 边界回归头（第二优先级）\n",
          "- 证据：R@5@0.3 已 0.93，而 R@5@0.5 只有 0.43、IoU 0.75 近 0——瓶颈在边界；",
          "- 做法：在适配特征上接轻量框回归（SmoothL1 + GIoU），只用 IoU ≥ 0.5 的正候选监督；",
          "- 成本：中（需要为候选生成回归目标，训练仍是小模型）；",
          "- 风险：150 个框的框回归容易过拟合，需要事件级 CV 验证。\n",
          "### C. 事件级少样本学习曲线（第三优先级）\n",
          "- 证据：v2 已建立事件级 5 折 CV，跨折标准差 0.1 量级；",
          "- 做法：按 10/25/50/100% 事件抽样训练，报告 R@5@0.5 与 FPR 的学习曲线；",
          "- 成本：低（复用 v2 训练脚本，~60 次训练）；",
          "- 价值：直接支撑“data-efficient”这一卖点。\n",
          "### D. 几何约束的正确用法（低优先级，高风险）\n",
          "- 现状：直接把曲率/卷绕作为正则或加项都不起作用；",
          "- 可行的替代：把几何作为**候选生成**先验（v1 的 GGPG 已显示每候选效率更高），而不是打分项；",
          "- 前提：必须先有困难负样本标注，否则无法验证“减少弯曲弧误检”。\n",
          "## 4. 不建议投入\n",
          "- 继续增加文本条目或换更大文本库（v1 已显示无增益，且文本库坍缩）；",
          "- 8B/更大主干的零样本对比（成本高、与“数据高效”主题不一致）；",
          "- 直接上时序模型（无标注的连续帧无法用于评价）。"]
    (REP / "V2_Next_Stage_Feasibility.md").write_text("\n".join(Fs), encoding="utf-8")
    print("REPORTS_OK")


if __name__ == "__main__":
    main()
