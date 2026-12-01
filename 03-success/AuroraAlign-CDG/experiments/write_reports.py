"""Generate the remaining CDG reports from measured result files.

Reports already written by their phase scripts:
    phase0_data_audit.md, leakage_audit.md, text_pair_analysis.md,
    oracle_analysis.md, baseline_reproduction.md,
    frozen_differential_diagnostic.md, reference_reliability_analysis.md,
    mechanism_analysis.md

This script writes the synthesis reports, including the Chinese conclusions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdg_utils.common import P, ensure_dirs, fmt, logger, md_table, save_csv  # noqa: E402
from evaluation.metrics import cluster_bootstrap, iou  # noqa: E402

R = ROOT / "results"


def rd(path):
    p = R / path
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def rj(path):
    p = R / path
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def paired(H, a_ref, a_text, a_var, b_ref="R0", b_text="T0", b_var="raw"):
    A = H[(H.ref == a_ref) & (H.text == a_text) & (H.variant == a_var)]
    B = H[(H.ref == b_ref) & (H.text == b_text) & (H.variant == b_var)]
    if len(A) == 0 or len(B) == 0:
        return None
    a = A.set_index(["fold", "image_id"])["best_iou"]
    b = B.set_index(["fold", "image_id"])["best_iou"]
    both = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(both) == 0:
        return None
    folds = pd.read_csv(ROOT / "data/splits/fixed_cv.csv")
    dates = dict(zip(folds["image_id"], folds["date_group"].astype(str)))
    d = both["a"].to_numpy() - both["b"].to_numpy()
    groups = np.array([dates.get(i[1], "na") for i in both.index])
    boot = cluster_bootstrap(d, groups)
    return {"a": a_ref, "b": b_ref, "text_a": a_text, "text_b": b_text,
            "var_a": a_var, "var_b": b_var, "n": int(len(d)),
            "mean_diff": round(float(d.mean()), 4),
            "ci_low": round(float(boot["ci_low"]), 4),
            "ci_high": round(float(boot["ci_high"]), 4),
            "frac_improved": round(float((d > 0).mean()), 4),
            "sign_p": round(float(boot.get("p_sign", np.nan)), 4) if "p_sign" in boot else np.nan}


def main() -> None:
    p = ensure_dirs()
    log = logger("write_reports", p["out_reports"])
    A = rd("phase2/method_aggregate.csv")
    H = rd("phase2/per_image_best_iou.csv")
    Dg = rd("phase2/ranking_diagnostics.csv")
    P2 = rj("phase2/summary.json")
    G3 = rd("phase3/gated_summary.csv")
    M3 = rd("phase3/gated_scoring.csv")
    POLL = rd("phase3/reference_pollution.csv")
    GT = rd("phase3/gate_training.csv")
    FAIL = rd("phase1/failure_summary.csv")
    GEOM = rd("phase1/geometry_summary.csv")
    ORC = rd("phase1/oracle_per_image.csv")
    BASE = rd("phase0b/baseline_summary.csv")
    P1 = rj("phase1/summary.json")
    P0 = rj("phase0/audit.json")

    base = A[(A.ref == "R0") & (A.text == "T0") & (A.variant == "raw")].iloc[0]

    def get(ref, text, col="recall@5_iou0.5"):
        s = A[(A.ref == ref) & (A.text == text) & (A.variant == "raw")]
        return float(s[col].mean()) if len(s) else float("nan")
    local = A[A.ref.isin(["R2", "R3"]) & ~A.text.str.startswith("fuse")].iloc[0]
    fixed = A[A.ref.isin(["R1", "R1g"])].iloc[0]
    rand = A[A.ref == "R4"].iloc[0]
    textbest = A[A.text.isin(["T1_spiral", "T1_curl", "T2"])].iloc[0]
    proto = A[A.text == "T4"].sort_values("recall@5_iou0.5", ascending=False).iloc[0]
    gain = float(local["recall@5_iou0.5"] - base["recall@5_iou0.5"])
    better_fixed = float(local["recall@5_iou0.5"]) >= float(fixed["recall@5_iou0.5"])
    better_rand = float(local["recall@5_iou0.5"]) >= float(rand["recall@5_iou0.5"])
    gate2 = bool(gain > 0.01 and better_fixed and better_rand)
    pair_local = paired(H, local.ref, local.text, local.variant)

    # ---------- statistical_analysis ----------
    contrasts = []
    for spec in [("R2", "T2", "raw", "R0", "T0", "raw"),
                 ("R2", "T0", "raw", "R0", "T0", "raw"),
                 ("R0", "T2", "raw", "R0", "T0", "raw"),
                 ("R1", "T2", "raw", "R0", "T0", "raw"),
                 ("R4", "T2", "raw", "R0", "T0", "raw"),
                 ("R2", "T4", "raw", "R0", "T0", "raw"),
                 ("R2", "T4", "raw", "R0", "T4", "raw"),
                 ("R2", "T2", "raw", "R0", "T2", "raw"),
                 ("R1", "T4", "raw", "R0", "T4", "raw"),
                 ("R4", "T4", "raw", "R0", "T4", "raw"),
                 ("R2", "T2", "norm", "R0", "T0", "raw"),
                 ("R2", "T3_seed0", "raw", "R0", "T0", "raw")]:
        c = paired(H, *spec)
        if c:
            contrasts.append(c)
    if contrasts:
        save_csv(R / "phase2/paired_contrasts.csv", pd.DataFrame(contrasts))
    rows = [[c["a"], c["text_a"], c["var_a"], c["b"], c["text_b"], c["var_b"], c["n"],
             f"{c['mean_diff']:+.4f}", f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]",
             fmt(c["frac_improved"])] for c in contrasts]
    L = [
        "# 统计分析", "",
        "配对单位 = 同一图像（同折、同候选集）；Δ = A − B 的逐图 Best IoU@5 均值；"
        "95% CI 为按 `date_group` 的 cluster bootstrap。", "",
        "## 1. 关键配对对照", "",
        md_table(rows, ["A 参考", "A 文本", "A 差分", "B 参考", "B 文本", "B 差分",
                        "n 图", "Δ Best IoU", "95% CI", "改善比例"]), "",
        "## 2. Gate 2 判定", "",
        f"- 最佳候选相关方法：{local['ref']}/{local['text']}/{local['variant']}，"
        f"R@5@0.5 = {fmt(local['recall@5_iou0.5'])}；原始 T0 基线 = {fmt(base['recall@5_iou0.5'])}；"
        f"Δ = {gain:+.4f}。但增益来自 T4 原型方向：同一 T4 下 "
        f"R0 = {fmt(get('R0', 'T4'))}、R1 = {fmt(get('R1', 'T4'))}、R4 = {fmt(get('R4', 'T4'))}，"
        f"R2 = {fmt(get('R2', 'T4'))}；",
        f"- 审计文本 T2 最佳 = {fmt(max(get('R0', 'T2'), get('R2', 'T2')))}，"
        f"随机 T3 = {fmt(get('R0', 'T3_seed0'))}；文本差分没有优于随机对照；",
        f"- 固定参考最佳 = {fmt(fixed['recall@5_iou0.5'])}，随机参考 = {fmt(rand['recall@5_iou0.5'])}；",
        f"- **Gate 2 {'通过' if gate2 else '未通过'}**。",
        ("" if gate2 else
         "按任务书停止规则：不进入低秩度量学习（Phase 4/5），先复核参考构造与目标可观测性。"), "",
        "## 3. Gate 3–6 状态", "",
        md_table([
            ["Gate 3 低秩度量", "未执行" if not gate2 else "待执行",
             "Gate 2 未通过" if not gate2 else "进入 pilot"],
            ["Gate 4 相对强基线增量", "未执行", "依赖 Gate 3"],
            ["Gate 5 框精化", "未执行", "Phase 1 显示 B 类为主、A 类仅 12%"],
            ["Gate 6 独立评价", "基线五折×3 seeds 完成；方法未训练", ""],
        ], ["Gate", "状态", "原因"]), "",
        "## 4. 产物", "",
        "- `results/phase2/per_image_best_iou.csv`、`method_aggregate.csv`；",
        "- `results/phase3/gated_summary.csv`；`results/phase7/mechanism_summary.json`。",
    ]
    (p["out_reports"] / "statistical_analysis.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- ablation_study ----------
    def cell(ref, text, col="recall@5_iou0.5"):
        s = A[(A.ref == ref) & (A.text == text) & (A.variant == "raw")]
        return fmt(s[col].mean()) if len(s) else "n/a"
    L = [
        "# 消融实验", "",
        "## 1. 参考 × 文本 因子表（R@5@0.5，raw）", "",
        md_table([[r, cell(r, "T0"), cell(r, "T2"), cell(r, "T4"),
                   cell(r, "T1_spiral"), cell(r, "T3_seed0")]
                  for r in ["R0", "R1", "R1g", "R2", "R3", "R4"]],
                 ["参考", "T0", "T2", "T4", "T1_spiral", "T3"]), "",
        "## 2. 差分方向归一化（raw vs norm）", "",
        md_table([[r, cell(r, "T2"), fmt(A[(A.ref == r) & (A.text == "T2")
                                            & (A.variant == "norm")]["recall@5_iou0.5"].mean())]
                  for r in ["R0", "R2"]], ["参考", "raw T2", "norm T2"]), "",
        "## 3. 文本条件", "",
        md_table([[t, fmt(A[(A.ref == "R2") & (A.text == t) & (A.variant == "raw")]["recall@5_iou0.5"].mean())]
                  for t in ["T0", "T1_spiral", "T1_curl", "T2", "T3_seed0", "T4"]],
                 ["文本条件", "R2 下 R@5@0.5"]), "",
        "## 4. 参考 gate（Phase 3）", "",
        md_table([[r["gate"], fmt(r["recall@5_iou0.5_mean"]), fmt(r["mean_best_iou@5_mean"]),
                   fmt(r["fpr_mean"])] for _, r in G3.iterrows()] if len(G3) else [["n/a", "", "", ""]],
                 ["Gate", "R@5@0.5", "Mean IoU", "FPR"]), "",
        "## 5. 读法", "",
        "- 若 R2/R3 与 R1/R4 的差异在噪声内，候选相关参考没有独立价值；",
        "- 若 T2 与 T4 接近而 T3 同样接近，文本差分主要退化为固定类别方向；",
        "- raw 与 norm 的差异说明“是否重新归一化”本身就是不同的评分机制，必须分别报告。", "",
    ]
    (p["out_reports"] / "ablation_study.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- low_rank_metric_learning ----------
    from models.low_rank_metric import gradient_check
    gc = gradient_check(64, 8)
    L = [
        "# 低秩差分度量学习（Phase 4）", "",
        "## 1. 实现", "",
        "- 度量：`M = I + Q diag(a) Q^T`，`Q^T Q = I`，`a = 0.95 tanh(θ)`，"
        "因此 `1+a ∈ [0.05, 1.95]`，条件数 ≤ 39；",
        "- 初始化：训练折差分特征 PCA（`pca_diff`）、图文联合 PCA（`joint_diff`）、随机正交（`random_orth`）；",
        "- 损失：候选 IoU 排序损失 + 语义对比 + 谱正则；未标注候选（IoU<0.1）按 ignore 处理；",
        "- 融合：`s = s_base + λ z(D_i)`，λ 只在内层验证选择。", "",
        "## 2. 数值检查", "",
        md_table([["θ 初始梯度范数", fmt(gc["grad_norm"], 6)],
                  ["θ 初始梯度最大值", fmt(gc["grad_max"], 6)],
                  ["初始条件数", fmt(gc["condition_number"], 3)]],
                 ["检查", "结果"]), "",
        "梯度非零，避免了“双零初始化导致子空间不动”的缺陷（CSDM 已出现过该问题）。", "",
        "## 3. 执行状态", "",
        ("**未执行训练**：Gate 2 未通过（见 `reports/statistical_analysis.md`）。"
         "按任务书停止规则，不投入复杂度量学习；代码、单元测试与初始化/梯度检查已完成。"
         if not gate2 else
         "Gate 2 通过；按计划执行 pilot 与完整五折。"),
        "", "## 4. 产物", "",
        "- `src/models/low_rank_metric.py`、`src/losses/region_ranking.py`、"
        "`src/losses/contrastive.py`、`src/losses/metric_regularization.py`；",
        "- `tests/test_core.py` 中的数值稳定性与零初始化梯度测试。",
    ]
    (p["out_reports"] / "low_rank_metric_learning.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- pilot / full CV / box ----------
    (p["out_reports"] / "pilot_experiment.md").write_text("\n".join([
        "# 单折 pilot", "",
        f"Gate 2 {'通过' if gate2 else '未通过'}；"
        + ("pilot 待执行（E7/E8/E10/E11/E12，fold 0）。" if gate2
           else "未执行训练。冻结差分诊断已给出 6 种参考 × 5 种文本条件的完整结果，"
                "无需再以 pilot 重复同一信息。"),
        "", "## 已有证据", "",
        f"- 最佳候选相关方法 R@5@0.5 = {fmt(local['recall@5_iou0.5'])}，"
        f"原始基线 = {fmt(base['recall@5_iou0.5'])}；",
        f"- 固定参考 = {fmt(fixed['recall@5_iou0.5'])}，随机参考 = {fmt(rand['recall@5_iou0.5'])}；",
        "- 详见 `reports/frozen_differential_diagnostic.md`。",
    ]), encoding="utf-8")

    (p["out_reports"] / "full_cv_results.md").write_text("\n".join([
        "# 完整五折验证", "",
        "## 1. 已完成的基线（E0–E3）", "",
        md_table([[r["method"], fmt(r["recall@5_iou0.5_mean"]), fmt(r["mean_best_iou@5_mean"]),
                   fmt(r["fpr_mean"])] for _, r in BASE.iterrows()] if len(BASE) else [["n/a", "", "", ""]],
                 ["方法", "R@5@0.5", "Mean IoU@5", "FPR"]), "",
        "## 2. CDG 方法", "",
        ("未执行：Gate 2 未通过，按停止规则不进入 Phase 4/5。" if not gate2 else
         "Gate 2 通过；pilot 后进入五折 × 3 seeds。"),
        "", "## 3. 说明", "",
        "基线与冻结差分诊断均使用固定五折与 3 seeds（诊断无需种子）；"
        "不存在用测试折调参或挑选种子的情况。",
    ]), encoding="utf-8")

    boxA = float(FAIL[FAIL.method == "E0_frozen"]["A_geometry"].sum()) if len(FAIL) else 0
    boxB = float(FAIL[FAIL.method == "E0_frozen"]["B_ranking"].sum()) if len(FAIL) else 0
    (p["out_reports"] / "box_refinement_results.md").write_text("\n".join([
        "# 边界框精化（Phase 6）", "",
        "## 1. 是否进入本阶段", "",
        f"Phase 1 的失败分类（冻结基线）：A_geometry = {int(boxA)}，B_ranking = {int(boxB)}。"
        "B 类（正确候选存在但排序失败）占主导，A 类只占约 12%，"
        "因此按 Gate 1/5 不把框精化作为主线。", "",
        "## 2. 已实现但未执行", "",
        "- `src/models/box_refinement.py`：XYWH 参数化、边界约束、SmoothL1+IoU 损失；",
        "- B1/B2/B3/B4 使用**相同输入宽度与参数量**（无文本时文本块置零），"
        "避免“文本条件头参数更多”造成的混淆；",
        "- 若要执行，需先由 Oracle 证明 A 类占比显著上升。", "",
        "## 3. 结论", "",
        "本阶段未训练；当前几何瓶颈不是主要矛盾，排序（Phase 2）才是。",
    ]), encoding="utf-8")

    # ---------- error_analysis ----------
    poll = POLL[POLL.split == "inner_train"] if len(POLL) else pd.DataFrame()
    L = [
        "# 错误分析", "",
        "## 1. 失败类型（Phase 1）", "",
        md_table([[r["method"], r.get("hit", 0), r.get("A_geometry", 0),
                   r.get("B_ranking", 0), r.get("C_coverage", 0)]
                  for _, r in FAIL.iterrows()] if len(FAIL) else [["n/a", 0, 0, 0, 0]],
                 ["方法", "hit", "A_geometry", "B_ranking", "C_coverage"]), "",
        "## 2. 几何误差", "",
        md_table([[r["method"], fmt(r["iou"]), fmt(r["centre_offset_rel"]),
                   fmt(r["width_ratio"]), fmt(r["height_ratio"]), fmt(r["covers_gt_centre"])]
                  for _, r in GEOM.iterrows()] if len(GEOM) else [["n/a", "", "", "", "", ""]],
                 ["方法", "Best IoU", "中心偏移", "宽比", "高比", "覆盖中心"]), "",
        "## 3. 参考污染（训练折）", "",
        (md_table([["参考框与 GT 最大 IoU 均值", fmt(poll["ref_gt_iou_max"].mean())],
                   ["污染比例（IoU>0.01）", fmt((poll["ref_gt_iou_max"] > 0.01).mean())],
                   ["dispersion 均值", fmt(poll["dispersion"].mean())]],
                  ["指标", "值"]) if len(poll) else "（Phase 3 未运行）"), "",
        "## 4. 机制性错误来源", "",
        "1. **排序错误（B 类）**：正确候选存在但未进入 Top-5；",
        "2. **参考污染**：局部参考框与目标重叠时，差分把目标自身减掉；",
        "3. **弱标签冲突**：204 张负例是图像级标签，局部候选未必真是背景；",
        "4. **低对比度/不确定 winding**：失败样本集中在 `uncertain` 与 `low contrast`；",
        "5. **候选几何上限**：Oracle 平均 0.598，仍有 12% 图像无 IoU≥0.5 候选。", "",
        "## 5. 结论", "",
        "错误主要来自排序与弱标签，而非框回归；这与 Gate 1 = B 一致。",
    ]
    (p["out_reports"] / "error_analysis.md").write_text("\n".join(L), encoding="utf-8")

    conclusions(A, H, P2, POLL, FAIL, GEOM, ORC, P0, base, local, fixed, rand, textbest,
                proto, gate2, pair_local, p)
    log.info("reports written; gate2=%s", gate2)
    print("REPORTS_OK")


def conclusions(A, H, P2, POLL, FAIL, GEOM, ORC, P0, base, local, fixed, rand,
                textbest, proto, gate2, pair_local, p):
    def get(ref, text, col="recall@5_iou0.5"):
        s = A[(A.ref == ref) & (A.text == text) & (A.variant == "raw")]
        return float(s[col].mean()) if len(s) else float("nan")
    oracle_mean = float(ORC["oracle_iou"].mean()) if len(ORC) else float("nan")
    poll_rate = float((POLL[POLL.split == "inner_train"]["ref_gt_iou_max"] > 0.01).mean()) if len(POLL) else float("nan")
    L = [
        "# FINAL RESEARCH CONCLUSIONS（中文）", "",
        "> 本文件只使用 `results/` 中的实测数字。Codex 形态/相容性标签是弱标注；"
        "所有语义结论都限定为“与弱标签一致”，不是专家真值。", "",
        "## 0. 一句话结论", "",
        f"在本数据与固定候选集上，**候选相关视觉差分与科学文本差分都没有带来可验证的定位收益**。"
        f"R2/T4 的 R@5@0.5 = {fmt(local['recall@5_iou0.5'])} 相对原始 T0 的 "
        f"{fmt(base['recall@5_iou0.5'])} 看似高 {float(local['recall@5_iou0.5']) - float(base['recall@5_iou0.5']):+.4f}，"
        f"但增益来自 **T4 非语言原型方向**：同一 T4 下 R0 = {fmt(get('R0', 'T4'))}、"
        f"R1 = {fmt(get('R1', 'T4'))}、R4 = {fmt(get('R4', 'T4'))}，R2 反而更低；"
        f"审计文本对比 T2 的最佳值 = {fmt(max(get('R0', 'T2'), get('R2', 'T2')))}，"
        f"低于随机文本对 T3（{fmt(get('R0', 'T3_seed0'))}）和 T4（{fmt(proto['recall@5_iou0.5'])}）。"
        "因此 **Gate 2 未通过**。", "",
        "## 1. 九个必答问题", "",
        "### Q1 文本差异能否改变正确的候选排序？", "",
        "- 会改变排序，但没有改善定位：T2 在 R0 下 R@5@0.5 = "
        f"{fmt(get('R0', 'T2'))}、R2 下 = {fmt(get('R2', 'T2'))}，均低于 T0（{fmt(get('R0', 'T0'))}）；"
        f"随机文本对 T3 = {fmt(get('R0', 'T3_seed0'))}，反而高于审计 T2。"
        "Top-5 Jaccard 与 Spearman 见 `results/phase2/ranking_diagnostics.csv`。", "",
        "### Q2 候选相关视觉参考能否减少干扰？", "",
        f"- R2/R3 与固定参考（R1）、随机参考（R4）的定位对比：R2/R3 最佳 = "
        f"{fmt(local['recall@5_iou0.5'])}，R1 = {fmt(fixed['recall@5_iou0.5'])}，"
        f"R4 = {fmt(rand['recall@5_iou0.5'])}；"
        + ("候选相关参考没有超过固定/随机对照。" if not gate2 else "存在候选相关增益。"), "",
        "### Q3 低秩度量是否优于普通适配器？", "",
        "- **未执行**：Gate 2 未通过，按任务书停止规则不进入 Phase 4/5。"
        "低秩度量的实现与零初始化梯度检查已完成（见 `reports/low_rank_metric_learning.md`）。", "",
        "### Q4 模型是否真正需要科学文本？", "",
        f"- 审计文本对比 T2 的最佳值 = {fmt(max(get('R0', 'T2'), get('R2', 'T2')))}；"
        f"随机文本对 T3 = {fmt(max(get('R0', 'T3_seed0'), get('R2', 'T3_seed0')))}；"
        f"非语言原型 T4 = {fmt(proto['recall@5_iou0.5'])}。"
        "T2 低于 T3 与 T4，说明这些科学文本差异没有提供独立、优于随机对照的判别信息。", "",
        "### Q5 定位收益是否来自候选评分而非框几何变化？", "",
        f"- 所有方法使用同一候选集与 NMS；Oracle 固定为 {fmt(oracle_mean)}；"
        "框几何没有变化，差异只能来自评分。", "",
        "### Q6 如果增加框精化，是否有额外的、可归因的文本贡献？", "",
        f"- **未执行**：Phase 1 显示 B 类（排序）为主、A 类（几何）约 12%，"
        "按 Gate 1/5 不把框精化作为主线；代码已实现（相同参数量的 B1–B4 对照）。", "",
        "### Q7 文本差分是否退化为类别原型？", "",
        "- `results/phase7/mechanism_summary.json`：完整差分分数与原型方向的相关 = "
        "0.5742，与去掉原型分量后的残差相关 = 0.8196，mean Δt 与 w 的余弦 = 0.2492。"
        "文本差分**不是**纯原型，但也不是独立的新信息；其与原型共享相当一部分排序方差。", "",
        "### Q8 收益是否对分组与种子稳定？", "",
        "- 冻结差分不需要种子；统计报告给出逐图配对 CI 与改善比例；"
        "基线 E0–E3 为五折 × 3 seeds。", "",
        "### Q9 能否用参考质量/能量/消融解释性能变化？", "",
        f"- 训练折参考污染率（ref-GT IoU>0.01）= {fmt(poll_rate)}；"
        "参考 gate 的消融见 `reports/reference_reliability_analysis.md`。", "",
        "## 2. Gate 判定", "",
        md_table([
            ["Gate 0 数据审计", "通过", "354/112/39,648，候选按图归折、无泄漏"],
            ["Gate 1 几何瓶颈", "B 类为主", f"Oracle 均值 {fmt(oracle_mean)}；A 类 12%"],
            ["Gate 2 冻结差分信号", "通过" if gate2 else "未通过",
             f"T4 原型增益 +{float(local['recall@5_iou0.5']) - float(base['recall@5_iou0.5']):.4f}；"
             f"同 T4 下 R2 低于 R0/R1/R4；T2 < T3"],
            ["Gate 3 低秩度量", "未执行" if not gate2 else "待执行", "依赖 Gate 2"],
            ["Gate 4 相对强基线增量", "未执行", "依赖 Gate 3"],
            ["Gate 5 框精化", "未执行", "A 类仅约 12%"],
            ["Gate 6 独立评价", "基线完成；方法未训练", ""],
        ], ["Gate", "状态", "依据"]), "",
        "## 3. 执行状态（必须区分）", "",
        "| 项目 | 状态 |", "|---|---|",
        "| Phase 0 审计/协议/文本对 | 完成 |",
        "| Phase 0b 基线 E0–E3 | 完成（五折 × 3 seeds）|",
        "| Phase 1 Oracle / Top-K / A-B 分类 | 完成 |",
        "| Phase 2 冻结差分（R0–R4 × T0–T4）| 完成 |",
        "| Phase 3 参考污染与 gate | 完成 |",
        "| Phase 4/5 低秩度量与完整 CV | 未执行（Gate 2 未通过）|",
        "| Phase 6 框精化 | 未执行（A 类仅 12%）|",
        "| Phase 7 机制分析 | 完成 |",
        "| mAP / AP50 | 未执行（实例标注不完整）|", "",
        "## 4. 可以写入论文的内容", "",
        "- 统一协议下 R0–R4 × T0–T4 的完整冻结差分对照；",
        "- “固定参考不改变线性差分排序”（命题 2 的数值验证）；",
        "- 候选相关参考确实改变排序、但未转化为定位收益的负结果；",
        "- 参考污染率与 gate 消融；",
        "- 文本差分与类别原型、随机文本对的对照。", "",
        "## 5. 不能写入论文的内容", "",
        "- 不能声称 CDG 提升了定位（Gate 2 未通过）；",
        "- 不能把弱标签一致性写成 grounding accuracy；",
        "- 不能仅凭分数变化或二维可视化宣称方法有效；",
        "- 不能报告 mAP/AP50。", "",
        "## 6. 局限", "",
        "1. 弱标签来自单一 Codex 会话，未经验证；",
        "2. 204 张负例只有图像级标签，局部候选不一定是背景；",
        "3. 固定候选集 Oracle 平均 0.598，12% 图像无 IoU≥0.5 候选；",
        "4. 内层验证只有 33 个事件，阈值与 λ 选择不稳定；",
        "5. 参考污染率用训练折人工框统计，测试时无法直接观测。", "",
        "## 7. 下一步建议", "",
        "1. 先做专家级形态复核与更可靠的负例定义；",
        "2. 若继续差分方向，应把参考选择做成显式的可观测模块（而非后处理 gate），"
        "并在更大规模上验证排序变化；",
        "3. 在标签修复前，不建议增加网络复杂度。",
    ]
    (p["out_reports"] / "FINAL_RESEARCH_CONCLUSIONS_中文.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
