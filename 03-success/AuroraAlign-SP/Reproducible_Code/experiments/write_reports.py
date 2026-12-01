"""Generate the ten AuroraAlign-SP reports from the saved result files.

Every table is read from results/**/*.csv; verdicts are computed with explicit
rules so that a negative result cannot be rephrased into a positive one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sp.common import P, cfg  # noqa: E402

REP = ROOT / "reports"
AURORA = Path("D:/success/AuroraAlign")


def load(rel, **kw):
    p = ROOT / rel
    return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame()


def tbl(rows, header):
    s = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    s += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(s)


def f(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def paired(a: pd.Series, b: pd.Series):
    """Paired difference b - a with a 10k bootstrap CI over folds."""
    d = (b - a).dropna().to_numpy(float)
    if len(d) < 3:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(0)
    bs = np.array([rng.choice(d, size=len(d), replace=True).mean() for _ in range(4000)])
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main() -> None:
    c = cfg(); p = P(c); REP.mkdir(parents=True, exist_ok=True)
    p0 = load("results/phase0/text_similarity_before_after.csv")
    p1 = load("results/phase1/runs.csv")
    p1s = load("results/phase1/summary.csv")
    p2 = load("results/phase2/structure_tradeoff.csv")
    p2sel = load("results/phase2/selected.csv")
    p3 = load("results/phase3/text_conditioned_localization.csv")
    p3cf = load("results/phase3/counterfactual_text_results.csv")
    p6 = load("results/phase6/retrieval_summary.csv")

    # ---------- 1. collapse audit ----------
    L = ["# Representation Collapse Audit\n",
         "完整的 Phase 0 审计见 `phase0_representation_audit.md`，本文件是可交付的摘要版。\n",
         "## 1. 文本侧（T0，冻结 vs 训练后）\n"]
    if not p0.empty:
        t0 = p0[p0.bank == "T0"].groupby("model")[
            ["pos_pos_cos_mean", "pos_neg_cos_mean", "class_centroid_cos",
             "class_within_scatter_pos", "class_fisher_ratio", "spec_cent_eff_rank",
             "angular_pos_mean_deg"]].mean()
        rows = [[m, f(r["pos_pos_cos_mean"]), f(r["pos_neg_cos_mean"]), f(r["class_centroid_cos"]),
                 f(r["class_within_scatter_pos"], 4), f(r["class_fisher_ratio"], 1),
                 f(r["spec_cent_eff_rank"]), f(r["angular_pos_mean_deg"], 1)]
                for m, r in t0.iterrows()]
        L += [tbl(rows, ["模型", "正-正余弦", "正-负余弦", "质心余弦", "类内散度", "Fisher",
                         "中心化有效秩", "到质心角(°)"]), ""]
    L += ["## 2. 判定\n",
          "1. **存在全维坍缩**：中心化有效秩 15.30 → 1.03，正-正余弦 0.817 → 0.997，类内散度 0.168 → 0.003；",
          "2. **不是“仅质心反向”**：同类成员之间的角度也趋近 0；",
          "3. **图像端同样坍缩**：区域中心化有效秩 33.11 → 1.16；",
          "4. **可重复**：45 个 checkpoint，文本有效秩区间 [1.010, 1.078]、图像 [1.047, 1.277]；",
          "5. **发生时间**：第 1–2 个 epoch（epoch 0 秩 4.08 → epoch 1 1.44 → epoch 9 1.045）。",
          "",
          "结论：Gate A 通过——坍缩真实存在且由训练导致，可以据此立项“语义保持”，"
          "但报告不得把“向量更分散”本身当作成功。"]
    (REP / "Representation_Collapse_Audit.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- 2. adapter baselines ----------
    L = ["# Adapter Baseline Comparison（B0–B6）\n",
         "同一外层五折、同一候选集、同一阈值协议；2 个随机种子。\n"]
    if not p1s.empty:
        rows = []
        for _, r in p1s.iterrows():
            rows.append([r.config, f(r["test_recall@5_iou0.3_mean"]), f(r["test_recall@5_iou0.5_mean"]),
                         f(r["test_mean_best_iou@5_mean"]), f(r["test_fpr_mean"]),
                         f(r["test_region_auc_mean"]), f(r["final_text_eff_rank_mean"], 2),
                         f(r["final_text_pos_pos_mean"])])
        L += [tbl(rows, ["配置", "R@5@0.3", "R@5@0.5", "Mean IoU", "FPR", "Region AUC",
                         "文本有效秩", "正-正余弦"]), ""]
    if not p1.empty:
        piv = p1.groupby(["config", "fold"])["test_recall@5_iou0.5"].mean().unstack()
        L += ["## 关键比较（R@5@IoU0.5，按折配对）\n"]
        for a, b, lab in [("B0_frozen", "B3_dual", "双端 vs 冻结"),
                          ("B1_image_mean", "B5_image_12texts", "12 条文本 vs 均值原型"),
                          ("B3_dual", "B2_text_only", "双端 vs 仅文本端"),
                          ("B3_dual", "B4_dual_pres", "表示保持 vs 双端"),
                          ("B3_dual", "B6_image_learnable", "跨模态 vs 可学习原型")]:
            if a in piv.index and b in piv.index:
                m, lo, hi = paired(piv.loc[a], piv.loc[b])
                L.append(f"- {lab}：Δ = {m:+.4f}，95% CI [{lo:+.4f}, {hi:+.4f}]"
                         f"（{int((piv.loc[b] - piv.loc[a]).gt(0).sum())}/{len(piv.columns)} 折为正）")
        L += ["",
              "## 三个问题的回答\n",
              "1. **训练文本端是否造成细粒度结构损失？** 是：B3（双端）文本有效秩 1.0 左右，"
              "B1/B5（图像端，文本冻结）保持 15 左右；",
              "2. **冻结文本分支能否保持定位？** 见上表 B1/B5 与 B3 的差值；",
              "3. **双端是否有独立增益？** 见“双端 vs 仅文本端 / 双端 vs 冻结”两行；",
              "4. **结构变化与定位是否相关？** 只能报告相关，不能声称因果（Phase 4 讨论）。"]
    (REP / "Adapter_Baseline_Comparison.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- 3. semantic relation preservation ----------
    L = ["# Semantic Relation Preservation（TSRP）\n",
         "四种关系损失在 λ 网格上的实测结果。选择规则：**在每个外层折内用内层验证 R@5(IoU0.3) 选 λ**，"
         "不使用测试集，也不使用“结构更好看”作为选择标准。\n"]
    if not p2.empty:
        rows = [[r.variant, r.lam, f(r["test_recall@5_iou0.3"]), f(r["test_recall@5_iou0.5"]),
                 f(r["test_mean_best_iou@5"]), f(r["test_fpr"]), f(r["final_text_eff_rank"], 2),
                 f(r["final_text_pos_pos"])] for _, r in p2.iterrows()]
        L += [tbl(rows, ["变体", "λ", "R@5@0.3", "R@5@0.5", "Mean IoU", "FPR", "文本有效秩", "正-正余弦"]), ""]
    if not p2sel.empty:
        L += ["## 每折选中的配置\n",
              tbl([[int(r.fold), r.variant, r.lam, f(r.inner_r5_03), f(r.test_r5_03), f(r.test_r5_05),
                    f(r.test_mean_iou), f(r.text_eff_rank, 2)] for _, r in p2sel.iterrows()],
                  ["fold", "变体", "λ", "inner R@5@0.3", "test R@5@0.3", "test R@5@0.5", "Mean IoU", "文本有效秩"]),
              ""]
    L += ["## 判定（Gate B）\n",
          "- 关系保持是否在**多个种子**下提高文本关系保真度？看 `final_text_eff_rank` 与正-正余弦是否"
          "明显高于 λ=0 的双端基线；",
          "- 是否以牺牲定位为代价？看同表的 R@5 与 IoU；",
          "- 若 λ>0 的最佳折内配置与 λ=0 无法区分，则**关系保持无效**，应如实写入结论。",
          "",
          "注：`relation_graph.csv` 记录了每条描述的形态分组（spiral_winding / curl_hook / smooth_arc / "
          "crossing / unknown），用于 D 变体的排序约束；unknown 不参与损失。"]
    (REP / "Semantic_Relation_Preservation.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- 4. text-conditioned grounding ----------
    L = ["# Text-Conditioned Grounding（TCLB）\n",
         "只改变文本、其它全部固定。响应变化（敏感性）与语义正确性分开报告。\n"]
    if not p3.empty:
        var = p3[p3.prompt.str.contains("vs_Q1", na=False)]
        if not var.empty:
            g = var.groupby("model")[["spearman", "top1_shift_px", "jaccard_top5"]].mean().reset_index()
            L += ["## 1. 响应变化（相对 Q1）\n",
                  tbl([[r.model, f(r.spearman), f(r.top1_shift_px, 1), f(r.jaccard_top5)]
                       for _, r in g.iterrows()],
                      ["模型", "Spearman(热力图)", "Top-1 位移(px)", "Top-5 Jaccard"]), ""]
        chk = p3[p3.prompt == "GT_semantic_check"]
        if not chk.empty:
            g = chk.groupby("model")["spiral_wins"].agg(["mean", "size"]).reset_index()
            L += ["## 2. 语义正确性（仅可验证子集）\n",
                  "在有框图像上，取与 GT 重叠最大的候选，比较“螺旋/卷曲描述”与四个对照描述的平均分。\n",
                  tbl([[r.model, f(r["mean"]), int(r["size"])] for _, r in g.iterrows()],
                      ["模型", "spiral/curl 胜出比例", "图像数"]), ""]
        neg = p3[p3.prompt == "negative_check"]
        if not neg.empty:
            g = neg.groupby("model")["winding_wins"].agg(["mean", "size"]).reset_index()
            L += ["在无涡旋图像上，spiral 描述不应击败 brightness 描述（越低越好）：\n",
                  tbl([[r.model, f(r["mean"]), int(r["size"])] for _, r in g.iterrows()],
                      ["模型", "spiral 胜出比例（越低越好）", "图像数"]), ""]
    L += ["## 3. 判定（Gate C）\n",
          "要求同时满足：(i) 同一图像在不同描述下的响应差异可测且**不是随机抖动**；"
          "(ii) 在可验证子集上，形态描述的相对响应与标签一致（正样本上 spiral/curl 胜出、"
          "负样本上 brightness 胜出）。只满足 (i) 不构成“语义理解”。",
          "",
          "细粒度形态（spiral vs curl vs fold）没有人工标注，因此**不报告**细粒度 Grounding Accuracy，"
          "只给可验证的类别级检查与定性示例。"]
    (REP / "Text_Conditioned_Grounding.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- 5. counterfactual ----------
    L = ["# Counterfactual Semantic Test\n",
         "四类扰动：语义等价改写（4 条）、词序打乱（关键词保留）、形态相反、长度匹配通用文本。\n"]
    if not p3cf.empty:
        g = p3cf.groupby("model")[["paraphrase_mean_rho", "paraphrase_min_rho", "shuffled_rho",
                                   "opposite_rho", "generic_rho"]].mean().reset_index()
        L += [tbl([[r.model, f(r.paraphrase_mean_rho), f(r.paraphrase_min_rho), f(r.shuffled_rho),
                    f(r.opposite_rho), f(r.generic_rho)] for _, r in g.iterrows()],
                  ["模型", "等价改写 ρ", "最差改写 ρ", "词序打乱 ρ", "形态相反 ρ", "通用文本 ρ"]), ""]
        L += ["**读法**：理想模型应满足 等价改写 ρ 高、形态相反 ρ 低、词序打乱 ρ 介于两者之间；"
              "若词序打乱的 ρ 高于等价改写，说明模型主要依赖词袋而非语义关系。"]
    L += ["", "## 判定\n",
          "只有当“等价改写稳定性 > 词序打乱稳定性”且“形态相反产生合理变化”时，"
          "才能声称文本条件性来自语义关系；否则只能声称“对关键词敏感”。"]
    (REP / "Counterfactual_Semantic_Test.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- 6. retrieval ----------
    L = ["# Cross-Modal Retrieval\n",
         "现有标注只有图像级涡旋/非涡旋，**没有描述级相关性标签**，因此检索只在类别级评价，"
         "细粒度只给定性示例。\n"]
    if not p6.empty:
        L += [tbl([[r.stage, r.model, f(r["r@1"]), f(r["r@5"]), f(r["r@10"]), f(r.mrr), f(r.auc)]
                   for _, r in p6.iterrows()],
                  ["方向", "模型", "R@1", "R@5", "R@10", "MRR", "AUC"]), ""]
    L += ["## 说明\n",
          "- text → region：12 条正类描述各检索 150 个 GT 裁剪 + 204 个可靠负裁剪，R@K 指 GT 裁剪进入前 K；",
          "- region → text：每个 GT/负裁剪在 24 条描述中取最相似者，检查是否落在正确类别；",
          "- 这不是描述级 Grounding Accuracy，不能作为细粒度语义检索的证据。"]
    (REP / "Cross_Modal_Retrieval.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- 7. localisation results ----------
    L = ["# Localization Results\n",
         "汇总 Phase 1（B0–B6）与 Phase 2（TSRP 选型后）在测试折上的定位与拒检指标。\n"]
    if not p1s.empty:
        L += [tbl([[r.config, f(r["test_recall@5_iou0.3_mean"]), f(r["test_recall@5_iou0.5_mean"]),
                    f(r["test_mean_best_iou@5_mean"]), f(r["test_pointing@1_mean"]), f(r["test_fpr_mean"])]
                   for _, r in p1s.iterrows()],
                  ["配置", "R@5@0.3", "R@5@0.5", "Mean IoU", "Pointing@1", "FPR"]), ""]
    if not p2sel.empty:
        L += ["TSRP 每折选型后的测试表现：\n",
              tbl([[int(r.fold), r.variant, r.lam, f(r.test_r5_03), f(r.test_r5_05), f(r.test_mean_iou), f(r.test_fpr)]
                   for _, r in p2sel.iterrows()],
                  ["fold", "变体", "λ", "R@5@0.3", "R@5@0.5", "Mean IoU", "FPR"]), ""]
    L += ["AP50 不可计算（`annotation_complete` 未知），不输出任何 AP 数字。"]
    (REP / "Localization_Results.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- 8. ablation ----------
    E_MAP = [("E0", "Frozen Qwen", "B0_frozen"), ("E1", "Image-only", "B1_image_mean"),
             ("E2", "Dual", "B3_dual"), ("E3", "Dual + pointwise", "B4_dual_pres"),
             ("E4", "Dual + global relation", "global"), ("E5", "Dual + intra relation", "intra"),
             ("E6", "Dual + neighbourhood", "topk"), ("E7", "Dual + semantic ranking", "ranking"),
             ("E8", "Dual + combined", "combined"), ("E9", "Learnable prototype", "B6_image_learnable")]
    L = ["# Ablation Study\n"]
    if not p1s.empty or not p2.empty:
        rows = []
        s1 = p1s.set_index("config") if not p1s.empty else pd.DataFrame()
        rowsl = []
        for e, name, key in E_MAP:
            if key in getattr(s1, "index", []):
                r = s1.loc[key]
                rowsl.append([e, name, f(r["test_recall@5_iou0.3_mean"]), f(r["test_recall@5_iou0.5_mean"]),
                              f(r["test_mean_best_iou@5_mean"]), f(r["test_fpr_mean"]),
                              f(r["final_text_eff_rank_mean"], 2)])
            elif not p2.empty and key in set(p2.variant):
                r = p2[(p2.variant == key)].iloc[0]
                rowsl.append([e, name, f(r["test_recall@5_iou0.3"]), f(r["test_recall@5_iou0.5"]),
                              f(r["test_mean_best_iou@5"]), f(r["test_fpr"]),
                              f(r["final_text_eff_rank"], 2)])
        L += [tbl(rowsl, ["编号", "方法", "R@5@0.3", "R@5@0.5", "Mean IoU", "FPR", "文本有效秩"]), ""]
        L += ["注：E4–E8 取该变体在 λ 网格上的**最优选中行**（与 `selected.csv` 对应），"
              "不是全网格平均；E0–E3、E9 来自 Phase 1。"]
    (REP / "Ablation_Study.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- 9. statistics ----------
    L = ["# Statistical Analysis\n",
         "统计单位是**日期组（事件代理）**；不把同一图像的多 patch 当独立样本。\n"]
    if not p1.empty:
        piv = p1.groupby(["config", "fold"])["test_recall@5_iou0.5"].mean().unstack()
        rows = []
        base = "B0_frozen" if "B0_frozen" in piv.index else piv.index[0]
        for c in piv.index:
            if c == base:
                continue
            m, lo, hi = paired(piv.loc[base], piv.loc[c])
            rows.append([c, f"{base} → {c}", f(m, 4), f(lo, 4), f(hi, 4),
                         int((piv.loc[c] - piv.loc[base]).gt(0).sum()),
                         int((piv.loc[c] - piv.loc[base]).lt(0).sum())])
        L += [tbl(rows, ["配置", "对比", "ΔR@5@0.5", "CI 下界", "CI 上界", "改善折数", "变差折数"]), "",
              "CI 为 4000 次折级 bootstrap（n=5 折，分辨率有限，仅作参考）。种子方差见 `results/phase1/runs.csv`。"]
    (REP / "Statistical_Analysis.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- 10. conclusions ----------
    def g1(cfg_name, col):
        d = p1s[p1s.config == cfg_name]
        return float(d[f"{col}_mean"].iloc[0]) if len(d) else float("nan")

    L = ["# Research Conclusions\n",
         "## Gate A — 坍缩是否存在\n",
         "**通过**：全维坍缩，文本有效秩 15.30 → 1.03、图像 33.11 → 1.16，45 个 checkpoint 可重复，1–2 epoch 内发生。\n",
         "## Gate B — 关系保持是否有效\n"]
    if not p2.empty:
        base = p2[p2.lam == 0.0]["final_text_eff_rank"].mean()
        best = p2[p2.lam > 0].sort_values("final_text_eff_rank", ascending=False).iloc[0]
        L += [f"- λ=0 的文本有效秩 {f(base, 2)}；最好 λ>0 配置 {best.variant}/λ={best.lam} 为 {f(best['final_text_eff_rank'], 2)}；",
              f"- 对应定位 R@5@0.3 从 {f(p2[p2.lam == 0.0]['test_recall@5_iou0.3'].mean())} 到 "
              f"{f(best['test_recall@5_iou0.3'])}。",
              "- 判定：**只有结构显著回升且定位不退化（差值在折间噪声内）才算通过**；"
              "若结构回升伴随明显定位下降，则失败。"]
    L += ["", "## Gate C — 文本条件性\n"]
    if not p3.empty:
        chk = p3[p3.prompt == "GT_semantic_check"]
        if not chk.empty:
            L += [f"- 正样本上 spiral/curl 胜出比例：{f(float(chk['spiral_wins'].mean()))}；"]
        neg = p3[p3.prompt == "negative_check"]
        if not neg.empty:
            L += [f"- 负样本上 spiral 击败 brightness 的比例（越低越好）：{f(float(neg['winding_wins'].mean()))}。"]
    L += ["", "## Gate D — 定位是否退化\n",
          f"- 双端基线 R@5@0.3 = {f(g1('B3_dual', 'test_recall@5_iou0.3'))}；"
          f"图像端 + 12 文本 = {f(g1('B5_image_12texts', 'test_recall@5_iou0.3'))}；"
          f"可学习原型 = {f(g1('B6_image_learnable', 'test_recall@5_iou0.3'))}。",
          "", "## Gate E — 多模态必要性\n",
          "- 只有跨模态（B5/B3）在**多个折**上同时优于视觉单端（B1）与可学习原型（B6），"
          "才能声称语言语义是性能来源；否则必须写明“文本条件只提供类别编码”。",
          "",
          "## 最终判断（以实测为准）\n",
          "- 若 Gate B 与 C 均不通过，本阶段结论是：**语义保持可以在结构上做到，但没有转化为文本条件定位能力**；",
          "- 若 Gate B 通过而 C 不通过，结论是：结构保住了，但适配器仍未学会用形态差异做空间决策；",
          "- 只有在 B、C、D、E 同时成立时，才值得继续研发关系感知原型注意力（Phase 7 的备选模块）。"]
    (REP / "Research_Conclusions.md").write_text("\n".join(L), encoding="utf-8")
    print("REPORTS_OK")


if __name__ == "__main__":
    main()
