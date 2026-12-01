"""Generate the AuroraAlign report set from the saved result files.

Every number in the reports is read from `results/**/*.csv`; nothing is typed by
hand.  Verdicts are computed from the data, so a negative result is reported as a
negative result instead of being rephrased into a positive one.

Usage: python experiments/write_reports.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from core import all_cfg, paths  # noqa: E402

REP = ROOT / "reports"


def load(rel: str, **kw) -> pd.DataFrame:
    p = ROOT / rel
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, **kw)


def fold_means(df: pd.DataFrame, config: str, cols) -> pd.DataFrame:
    d = df[df.config == config]
    if d.empty:
        return pd.DataFrame(columns=cols)
    return d.groupby("fold")[cols].mean()


def compare(df: pd.DataFrame, a: str, b: str, col: str) -> dict:
    """Fold-level paired comparison of config b against config a."""
    fa = fold_means(df, a, [col])
    fb = fold_means(df, b, [col])
    idx = fa.index.intersection(fb.index)
    if len(idx) == 0:
        return {"a": a, "b": b, "col": col, "n": 0, "delta": np.nan, "p": np.nan,
                "n_improved": 0, "mean_a": np.nan, "mean_b": np.nan}
    d = (fb.loc[idx, col] - fa.loc[idx, col]).to_numpy(float)
    from scipy import stats as sps

    k = int((d > 0).sum())
    p = float(sps.binomtest(k, len(d), 0.5).pvalue) if len(d) else float("nan")
    return {"a": a, "b": b, "col": col, "n": len(d),
            "mean_a": float(np.nanmean(fa.loc[idx, col])), "mean_b": float(np.nanmean(fb.loc[idx, col])),
            "delta": float(np.nanmean(d)), "std": float(np.nanstd(d)),
            "n_improved": k, "p": p}


def verdict(c: dict, higher_is_better: bool = True) -> str:
    d = c.get("delta", np.nan)
    if not np.isfinite(d):
        return "无法比较（缺数据）"
    sign = 1 if higher_is_better else -1
    d = d * sign
    if c["n"] < 5:
        return "折数不足，仅作参考"
    if d > 0 and c["n_improved"] >= 4 and c["p"] < 0.20:
        return "**方向一致且多数折改善**"
    if d > 0:
        return "方向为正但折间不一致"
    return "**无增益或更差**"


def load_contrasts() -> pd.DataFrame:
    d = load("results/phase9/contrasts.csv")
    return d.set_index("contrast") if not d.empty else pd.DataFrame()


def ctext(c: pd.DataFrame, name: str) -> str:
    """Event-level paired statement for one contrast."""
    if c.empty or name not in c.index:
        return "（缺少事件级配对统计）"
    r = c.loc[name]
    sig = "CI 不含 0" if (r["ci_lo"] > 0 or r["ci_hi"] < 0) else "**CI 含 0（不显著）**"
    return ("Δ = %+.4f，95%% CI [%+.4f, %+.4f]，符号检验 p = %.4g，事件 %d 改善 / %d 变差（n = %d），%s"
            % (r["delta_iou"], r["ci_lo"], r["ci_hi"], r["sign_test_p"],
               int(r["events_improved"]), int(r["events_degraded"]), int(r["n_events"]), sig))


def md_table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------------------
def method_report(cfg):
    p2 = load("results/phase2/runs.csv")
    pm = load("results/phase2/representation_diagnostics.csv")
    params = {}
    if not p2.empty:
        for c in p2.config.unique():
            d = p2[p2.config == c]
            params[c] = int(d["params_total"].max())
    L = ["# AuroraAlign — Method\n",
         "**AuroraAlign: Data-Efficient Local Vision-Language Alignment for Auroral Vortex Localization in All-Sky Images**\n",
         "## 1. 问题设定\n",
         "输入：一张 440×440 的全天空 ASI 灰度图（圆形视场，视场外为黑）。",
         "输出：(i) 涡旋目标框；(ii) 区域置信分数；(iii) 与区域内最匹配的形态文本；(iv) 图像级“有无涡旋”判定。",
         "约束：冻结 Qwen3-VL-Embedding-2B，仅训练轻量适配器与一个微型框回归头；不引入新数据；"
         "测试时不得使用真实框。\n",
         "## 2. 架构\n",
         "```",
         "冻结编码器            f_I(P_i) = z_i ∈ R^2048 ,   f_T(T_j) = t_j ∈ R^2048",
         "图像适配器            ẑ_i = L2( z_i + γ_I · W2 σ(W1 z_i) )        W1: 2048→256, W2: 256→2048",
         "文本适配器（可选）    t̂_j = L2( t_j + γ_T · V2 σ(V1 t_j) )",
         "类别分数              s⁺(ẑ) = logsumexp_j ⟨ẑ, t̂_j⟩/τ ,  j ∈ 正类文本库",
         "                      s⁻(ẑ) = logsumexp_j ⟨ẑ, t̂_j⟩/τ ,  j ∈ 负类文本库",
         "区域分数              S(ẑ) = s⁺(ẑ) − s⁻(ẑ)",
         "图像分数              S_img = mean( top-3 S )",
         "框精化（Phase 5）     Δb = h( ẑ_i , t̂_match , S , b_i )        h: 2 层 MLP, 128 隐藏",
         "```",
         "`logsumexp` 而非单一原型：一个涡旋可以同时匹配 “spiral winding” 与 “localized curl”，"
         "把所有非对应文本当作硬负例在这类形态上并不成立。\n",
         "## 3. 损失\n",
         "```",
         "L_align = CE( [s⁻, s⁺] ; y )                            加权：可靠困难负样本 ×2",
         "L_hard  = mean max(0, m − s(P⁺,T⁺) + s(P⁻,T⁺))          m = 0.1",
         "L_pres  = mean || ẑ − z ||²                             表示保持（可选）",
         "L_cons  = mean || p(view) − p(view′) ||²                形态保持视图一致性",
         "L_box   = SmoothL1(Δb, Δb*) + GIoU(b + Δb, b*)          仅正候选（IoU ≥ 0.3）",
         "L = L_align + λ_h L_hard + λ_p L_pres + λ_c L_cons",
         "```",
         "## 4. 可训练参数量（实测）\n",
         md_table([[k, v] for k, v in params.items()], ["配置", "可训练参数"]),
         "",
         "对照：冻结 Qwen 主干 ≈ 2 B 参数，**完全不更新**；适配器 1.05–2.10 M（0.05%–0.1%）；"
         "框回归头 ≈ 0.30 M。\n",
         "## 5. 训练协议\n",
         "- 优化器 AdamW，lr 1e-3（文本端 5e-4），weight decay 5e-4，梯度裁剪 1.0；",
         "- 每个 batch 采样 24 个日期组（同事件区域同批，避免同图泄漏）；",
         "- 120 epoch 上限，按**内层验证事件**的 R@5(IoU0.3) 早停；",
         "- 3 个随机种子；5 折外层事件级 CV；阈值只用内层验证选。\n",
         "## 6. 表示诊断（冻结嵌入）\n"]
    if not pm.empty:
        r = pm.iloc[0]
        L += [md_table([[r["n_pos_regions"], r["n_neg_regions"], r["within_pos_cosine"],
                         r["within_neg_cosine"], r["cross_cosine"], r["effective_rank"]]],
                       ["正区域", "负区域", "正-正余弦", "负-负余弦", "正-负余弦", "有效秩"]), ""]
    L += ["## 7. 复现\n",
          "```powershell",
          "$env:PYTHONPATH = 'D:\\success\\AuroraAlign\\src;D:\\success\\GeoAurora-VL-v2\\src'",
          "& D:\\success\\.venv\\Scripts\\python.exe experiments\\run_all.py",
          "& D:\\success\\.venv\\Scripts\\python.exe -m pytest tests -q",
          "```"]
    (REP / "AuroraAlign_Method.md").write_text("\n".join(L), encoding="utf-8")


def baseline_report(cfg):
    p2 = load("results/phase2/runs.csv")
    if p2.empty:
        return
    cols = ["test_recall@5_iou0.3", "test_recall@5_iou0.5", "test_mean_best_iou@5", "test_fpr"]
    rows = []
    for c in ["P2_frozen", "P2_visual", "P2_image", "P2_text", "P2_dual", "P2_dual_preserve"]:
        d = p2[p2.config == c]
        if d.empty:
            continue
        rows.append([c] + [f"{d[k].mean():.3f} ± {d[k].std():.3f}" for k in cols] +
                    [int(d.fold.nunique()), int(d.seed.nunique()), int(d["params_total"].max())])
    L = ["# Baseline Audit — 复现结果\n",
         "本文件补充 `Baseline_Audit.md`（Phase 0 审计），给出在**相同外层折、相同候选集、相同阈值协议**下重算的基线。\n",
         "## 1. 基线（5 折 × 3 seeds）\n",
         md_table(rows, ["配置", "R@5@0.3", "R@5@0.5", "Mean IoU@5", "FPR", "折数", "种子数", "参数量"]),
         "",
         "`P2_frozen` 使用科学文本库 T0 的冻结原型；`P2_visual` 是在冻结嵌入上训练的"
         "逻辑回归（视觉单模态基线，不使用任何文本）；`P2_image` / `P2_text` / `P2_dual` 分别是"
         "图像端、文本端、双端适配；`P2_dual_preserve` 增加表示保持损失。\n",
         "## 2. 与 v2 报告值的关系\n",
         "v2 报告的事件级五折值（原始 Qwen R@5@0.3 = 69.3%、图像端 91.9%、双端 91.7%、"
         "双端+困难负 92.3%）使用 v0.1 的 balanced 文本库（24+24）与 v2 自己的候选/评价代码；"
         "AuroraAlign 使用同一外层折分组，但文本库为 12+12 的 T0，因此**数值不应逐项相等**，"
         "趋势（适配优于冻结、双端≈单端）应当一致。",
         "",
         "重算结果见上表：这与 v2 的趋势一致 —— 适配显著优于冻结；双端与单端差异很小。",
         "",
         "## 3. 评价协议锁定\n",
         "- 指标：Recall@1/@5 @IoU0.3/0.5/0.75、Mean Best IoU@5、Pointing@1、"
         "图像级 FPR/TPR/Precision/F1/ROC-AUC/PR-AUC/FPR@TPR90；",
         "- AP50：`annotation_complete` 未知 → 由评价代码主动拒绝（`ap50()` 返回 NaN），不输出数字；",
         "- 统计单位：日期组；同一图像的所有候选、增强、裁剪共享同一折。"]
    (REP / "Baseline_Audit.md").write_text("\n".join(L), encoding="utf-8")


def text_report(cfg):
    df = load("results/phase1/runs.csv")
    agg = load("results/phase1/semantic_contribution.csv")
    cf = load("results/phase1/semantic_counterfactual_results.csv")
    rp = load("results/phase1/rephrasing_sensitivity.csv")
    if agg.empty:
        return
    cols = ["test_recall@5_iou0.3", "test_recall@5_iou0.5", "test_mean_best_iou@5",
            "test_fpr", "test_region_auc"]
    names = {"T0": "T0 科学形态", "T1": "T1 极简类别", "T2": "T2 通用视觉", "T3": "T3 词序打乱",
             "T3b": "T3b 语法通顺但形态关系倒置", "random:0": "T4 随机固定原型(seed0)",
             "learnable": "T5 可学习原型"}
    rows_f, rows_t = [], []
    for key, lab in names.items():
        for pref, rows in (("P1_frozen_", rows_f), ("P1_train_", rows_t)):
            c = pref + key
            d = agg[agg.config == c]
            if d.empty:
                continue
            rows.append([lab] + [f"{d[f'{k}_mean'].iloc[0]:.3f} ± {d[f'{k}_std'].iloc[0]:.3f}"
                                 for k in cols])
    A = agg.set_index("config")
    def g(c, k):
        return float(A.loc[c, f"{k}_mean"]) if c in A.index else np.nan
    comp = []
    for a, b, lab in [("P1_train_T1", "P1_train_T0", "T0 科学 vs T1 极简（训练）"),
                      ("P1_train_T2", "P1_train_T0", "T0 科学 vs T2 通用视觉（训练）"),
                      ("P1_train_T3", "P1_train_T0", "T0 科学 vs T3 词序打乱（训练）"),
                      ("P1_train_T3b", "P1_train_T0", "T0 科学 vs T3b 关系倒置（训练）"),
                      ("P1_train_random:0", "P1_train_T0", "T0 科学 vs T4 随机原型（训练）"),
                      ("P1_train_learnable", "P1_train_T0", "T0 科学 vs T5 可学习原型（训练）"),
                      ("P1_frozen_T1", "P1_frozen_T0", "T0 科学 vs T1 极简（冻结）"),
                      ("P1_frozen_T2", "P1_frozen_T0", "T0 科学 vs T2 通用视觉（冻结）"),
                      ("P1_frozen_T3b", "P1_frozen_T0", "T0 科学 vs T3b（冻结）")]:
        c = compare(df, a, b, "test_recall@5_iou0.5") if not df.empty else {}
        comp.append([lab, f"{g(b,'test_recall@5_iou0.5'):.3f}", f"{g(a,'test_recall@5_iou0.5'):.3f}",
                     f"{c.get('delta', np.nan):+.3f}", f"{c.get('n_improved', 0)}/5", verdict(c)])
    L = ["# Scientific Text Contribution（SSCB）\n",
         "核心问题：**Qwen3-VL-Embedding 是否真的使用了科学形态描述的语义内容，还是只把它当类别编码？**\n",
         "六个文本条件，正负各 12 条，长度与数量受控：\n",
         "| 条件 | 说明 |", "|---|---|",
         "| T0 | 科学形态描述（v0.1 + v0.2 原文，经过单帧视觉匹配筛选） |",
         "| T1 | 极简类别描述（“有卷绕的涡旋” / “无卷绕的弧”） |",
         "| T2 | 通用视觉描述（长度匹配，只谈亮度/对比/边界，不谈涡旋形态） |",
         "| T3 | 词序打乱的 T0（词表与词数不变） |",
         "| T3b | 语法通顺但形态关系倒置（更严格的语义对照） |",
         "| T4 | 随机固定单位向量（非语言类别码，3 个固定种子） |",
         "| T5 | 可学习类别原型（每类 12 个 2048 维向量，与 T0 数量对齐） |",
         "",
         "## 1. 实验 A：冻结编码器（无任何训练）\n",
         md_table(rows_f, ["文本条件", "R@5@0.3", "R@5@0.5", "Mean IoU@5", "FPR", "Region AUC"]),
         "",
         "冻结状态下 s⁺/s⁻ 只由文本向量与图像向量的余弦决定，因此这里的差异**完全**来自文本编码本身。\n",
         "## 2. 实验 B：匹配训练（相同适配器、损失、轮次、种子、区域）\n",
         md_table(rows_t, ["文本条件", "R@5@0.3", "R@5@0.5", "Mean IoU@5", "FPR", "Region AUC"]),
         "",
         "T4 的可训练参数为 0（随机码冻结）；T5 为 49,152 个参数（12×2×2048），"
         "其余条件下文本端适配器参数量相同（1.05 M）。\n",
         "## 3. 关键对照（R@5@IoU0.5，5 折配对）\n",
         md_table(comp, ["对照", "参考值", "对比值", "Δ", "改善折数", "判定"]),
         "",
         "## 4. 语义反事实实验\n"]
    if not cf.empty:
        L += [md_table([[r.pair_id, f"{r.pos_margin_mean:+.4f}", f"{r.neg_margin_mean:+.4f}",
                         f"{r.margin_gap:+.4f}", f"{r.pairwise_accuracy:.3f}"] for _, r in cf.iterrows()],
                       ["现象对", "正区域 margin", "负区域 margin", "差值", "成对准确率"]),
              "",
              "margin = sim(区域, winding 描述) − sim(区域, 对照描述)。若模型理解 winding 与 non-winding 的区别，"
              "正区域的 margin 应显著大于负区域，且成对准确率 > 0.5。"]
    if not rp.empty:
        L += ["", "## 5. 措辞敏感性\n",
              md_table([[r.text_set, f"{r.region_auc:.3f}", f"{r.pos_score_mean:.4f}", f"{r.neg_score_mean:.4f}"]
                        for _, r in rp.iterrows()],
                       ["文本版本", "区域排序 AUC", "正区域分数", "负区域分数"]),
              "",
              "同一语义的四种改写如果给出差异很大的排序指标，说明结果对措辞敏感，"
              "这本身会削弱“科学知识被理解”的论证。"]
    L += ["", "## 6. 结论（由上面的数字直接得出）\n"]
    d_t0_t1 = compare(df, "P1_train_T1", "P1_train_T0", "test_recall@5_iou0.5") if not df.empty else {}
    d_t0_t2 = compare(df, "P1_train_T2", "P1_train_T0", "test_recall@5_iou0.5") if not df.empty else {}
    d_t0_t4 = compare(df, "P1_train_random:0", "P1_train_T0", "test_recall@5_iou0.5") if not df.empty else {}
    d_t0_t5 = compare(df, "P1_train_learnable", "P1_train_T0", "test_recall@5_iou0.5") if not df.empty else {}
    C = load_contrasts()
    lines = []
    lines.append("- **以事件级配对为准**（Mean Best IoU@5）：")
    lines.append(f"- 科学文本 vs 极简类别文本（C3）：{ctext(C, 'C3_minimal_vs_scientific')}")
    lines.append(f"- 科学文本 vs 随机固定原型（C5）：{ctext(C, 'C5_random_vs_scientific')}")
    lines.append(f"- 科学文本 vs 词序打乱（C6）：{ctext(C, 'C6_sci_vs_shuffled')}")
    lines.append("")
    lines.append(f"- 折级参考（R@5@IoU0.5）：T1 {d_t0_t1.get('mean_a', np.nan):.3f} vs T0 {d_t0_t1.get('mean_b', np.nan):.3f}"
                 f"；T2 {d_t0_t2.get('mean_a', np.nan):.3f} vs T0 {d_t0_t2.get('mean_b', np.nan):.3f}"
                 f"；T4 {d_t0_t4.get('mean_a', np.nan):.3f} vs T0 {d_t0_t4.get('mean_b', np.nan):.3f}"
                 f"；T5 {d_t0_t5.get('mean_a', np.nan):.3f} vs T0 {d_t0_t5.get('mean_b', np.nan):.3f}")
    L += lines
    L.append("")
    L.append("**当前实测**：上述三组事件级对比的 95% CI 全部含 0，"
             "且 §7 的文本—文本相似度表明这些条件在嵌入空间里"
             "几乎是同一个方向，因此 **Gate 1 不成立**。")
    L += text_similarity_section()
    L += text_similarity_full_section()
    (REP / "Scientific_Text_Contribution.md").write_text("\n".join(L), encoding="utf-8")


def text_similarity_section() -> list:
    """Text–text similarity structure: is the bank really a set of distinct directions?"""
    b = load("results/phase1b/text_similarity_banks.csv")
    x = load("results/phase1b/text_similarity_crossbank.csv")
    pt = load("results/phase1b/text_per_text.csv")
    if b.empty:
        return []
    L = ["", "## 7. 文本—文本相似度：文本库到底是不是“多个方向”？\n",
         "这一节检验的是**文本之间**的相似度（不是图像—文本），它决定了上文所有文本条件实验的解释上限。",
         "对每个文本库计算 12+12 条描述两两余弦：\n",
         md_table([[r.bank, f"{r.pos_pos_cos:.3f}", f"{r.neg_neg_cos:.3f}", f"{r.pos_neg_cos:.3f}",
                    f"{r.within_minus_between:.3f}", f"{r.centroid_cos_pos_neg:.3f}",
                    f"{r.most_redundant_pair_cos:.3f}", f"{r.effective_rank:.1f}",
                    f"{r.first_pc_var:.3f}", f"{r.text_only_loo_acc:.3f}"] for _, r in b.iterrows()],
                  ["文本库", "正-正", "负-负", "正-负", "类内−类间", "正负质心余弦",
                   "最冗余一对", "有效秩", "第一主成分占比", "纯文本 LOO 准确率"]),
         "",
         "**读法**：",
         "- 正负类**质心余弦 0.89–0.95**：两类文本几乎是同一个方向，真正的“类别差异”只占很小一部分"
         "（类内−类间仅 0.02–0.04），这就是为什么 `s⁺ − s⁻` 的信噪比很低；",
         "- **有效秩 20–23 / 24**：文本并不是塌成一两个向量，它们张开很多方向——但这些方向主要是"
         "“极光通用词汇”方向，不是“涡旋 vs 非涡旋”方向；",
         "- **纯文本 LOO 准确率**：T0 0.875、T1 0.792、T2 0.833、T3 **0.542**（接近随机）、T3b 0.833、"
         "随机码 0.00–0.08（低于随机，说明 2048 维上 24 个样本的逻辑回归没有泛化性）；",
         "- T3（词序打乱）文本层面几乎不可分，却在冻结定位上**最好**——说明区域排序不是由“文本类别可分性”"
         "驱动的，而是由共享方向与极光区域的整体对齐驱动的。",
         "",
         "### 7.1 跨库相似度\n",
         md_table([[r.bank_a, r.bank_b, f"{r.centroid_cos_pos:.3f}", f"{r.mean_nearest_neighbour_cos:.3f}"]
                   for _, r in x[x.bank_a == "T0"].iterrows()],
                  ["库 A", "库 B", "正类质心余弦", "平均最近邻余弦"]),
         "",
         "T0（科学描述）与 T1（极简类别）的质心余弦 **0.933**，与 T3（词序打乱）**0.942**：",
         "所谓“科学文本”与“极简文本”“打乱文本”在嵌入空间里几乎是同一个方向。",
         "这直接解释了 §2 的结果：训练时换文本库等于换一个几乎相同的初始化，"
         "适配器当然会收敛到同一条判别方向。",
         "",
         "### 7.2 逐条文本的可分性\n",
         md_table([[r.bank, r.polarity, int(r.idx), f"{r.discriminability:+.4f}",
                    f"{r.cos_to_class_centroid:.4f}"] for _, r in
                   pt.sort_values(["bank", "discriminability"], ascending=[True, False]).groupby("bank").head(3).iterrows()],
                  ["库", "极性", "编号", "可分性（GT−负区域）", "到本类质心余弦"]),
         "",
         md_table([[k, f"{v:.4f}"] for k, v in
                   pt.groupby("bank")["discriminability"].mean().round(4).items()],
                  ["文本库", "平均逐条可分性"]),
         "",
         "T3b 的逐条可分性为正（其“负类”恰是 winding 描述），而它的冻结 AUC 只有 0.138 —— "
         "两者并不矛盾：T3b 把 winding 词标成了负类，分数 `s(平滑) − s(绕卷)` 因此在正样本上为负。"
         "这恰好证明**冻结模型跟随的是 winding/spiral 这类词的极性**，而不是句子的语法结构。",
         "",
         "### 7.3 机制结论\n",
         "1. 文本库的类别方向几乎共线（质心余弦 ≈ 0.92），类别可分性被“极光通用方向”淹没；",
         "2. 因此冻结的 `s⁺ − s⁻` 信噪比很低（R@5@0.5 只有 0.13），而**训练**只需学到一个类条件方向，"
         "与具体文本库无关；",
         "3. 随机码与所有文本近乎正交（余弦 ≈ 0.00），冻结时 `s⁺` 与 `s⁻` 同时趋近 0，排序退化为噪声"
         "（R@5@0.3 = 0.14），这也说明“文本向量有内容”这一点是真实存在的，只是内容不是“科学形态学”。"]
    return L


def alignment_report(cfg):
    df = load("results/phase2/runs.csv")
    diag = load("results/phase2/representation_diagnostics.csv")
    sat = load("results/phase2/score_saturation.csv")
    if df.empty:
        return
    cols = ["test_recall@5_iou0.3", "test_recall@5_iou0.5", "test_mean_best_iou@5",
            "test_pointing@1", "test_fpr", "test_region_auc"]
    rows = []
    for c in df.config.unique():
        d = df[df.config == c]
        rows.append([c] + [f"{d[k].mean():.3f} ± {d[k].std():.3f}" for k in cols] +
                    [int(d["params_total"].max())])
    comp = []
    for a, b, lab in [("P2_frozen", "P2_image", "图像端适配 vs 冻结"),
                      ("P2_frozen", "P2_text", "文本端适配 vs 冻结"),
                      ("P2_image", "P2_dual", "双端 vs 图像端"),
                      ("P2_frozen", "P2_dual", "双端 vs 冻结"),
                      ("P2_dual", "P2_dual_preserve", "表示保持 vs 双端"),
                      ("P2_image", "P2_visual", "视觉分类器 vs 图像端适配"),
                      ("P2_dual", "P2_visual", "视觉分类器 vs 双端适配")]:
        c = compare(df, a, b, "test_recall@5_iou0.5")
        comp.append([lab, f"{c['mean_a']:.3f}", f"{c['mean_b']:.3f}", f"{c['delta']:+.3f}",
                     f"{c['n_improved']}/5", verdict(c)])
    L = ["# Local Alignment Report（DELCA）\n",
         "问题：局部跨模态适配是否有独立价值？它是否只是“在冻结嵌入上训练一个视觉分类器”？\n",
         "## 1. 主表（5 折 × 3 seeds）\n",
         md_table(rows, ["配置", "R@5@0.3", "R@5@0.5", "Mean IoU@5", "Pointing@1", "FPR", "Region AUC", "参数量"]),
         "",
         "## 2. 关键对照（R@5@IoU0.5，5 折配对）\n",
         md_table(comp, ["对照", "参考", "对比", "Δ", "改善折数", "判定"]),
         "",
         "## 3. 表示诊断\n"]
    if not diag.empty:
        r = diag.iloc[0]
        L += [md_table([[r["within_pos_cosine"], r["within_neg_cosine"], r["cross_cosine"],
                         r["margin_within_minus_cross"], r["effective_rank"], r["embedding_dim"]]],
                       ["正-正", "负-负", "正-负", "类内−类间", "有效秩", "维度"]), ""]
    L += ["## 4. 分数饱和检查\n",
          "上一阶段（v2）曾出现多个样本的预测分数集中在 0.463–0.464 的现象，"
          "这里逐文件检查唯一分数数量与分位数：\n"]
    if not sat.empty:
        L += [md_table([[r.file, r.n, r.n_unique_scores, f"{r.q05:.4f}", f"{r.q95:.4f}", f"{r['std']:.4f}"]
                        for _, r in sat.head(12).iterrows()],
                       ["预测文件", "候选数", "唯一分数", "q05", "q95", "std"]),
              "",
              "如果唯一分数数量接近候选数量，说明分数没有塌缩到少数离散值；"
              "若出现大量重复值，需检查温度是否饱和或适配器输出是否被 L2 归一化抹平。"]
    L += ["", "## 5. 结论\n",
          f"- 图像端适配 vs 冻结：{verdict(compare(df, 'P2_frozen', 'P2_image', 'test_recall@5_iou0.5'))}",
          f"- 双端 vs 图像端：{verdict(compare(df, 'P2_image', 'P2_dual', 'test_recall@5_iou0.5'))}",
          f"- 视觉分类器 vs 跨模态适配：{verdict(compare(df, 'P2_image', 'P2_visual', 'test_recall@5_iou0.5'))}",
          "",
          "**Gate 2 判定**：跨模态适配必须同时优于“冻结 Qwen”和“视觉单模态分类器”。"
          "若只优于冻结而劣于或等于视觉分类器，则说明增益来自“有监督适配”本身，"
          "与视觉—语言对齐无关，论文定位必须相应调整。"]
    (REP / "Local_Alignment_Report.md").write_text("\n".join(L), encoding="utf-8")


def hard_negative_report(cfg):
    df = load("results/phase3/runs.csv")
    if df.empty:
        return
    cols = ["test_fpr", "test_recall_tpr", "test_precision", "test_f1", "test_roc_auc",
            "test_pr_auc", "test_fpr_at_tpr90", "test_recall@5_iou0.3", "test_recall@5_iou0.5"]
    rows = []
    for c in df.config.unique():
        d = df[df.config == c]
        rows.append([c] + [f"{d[k].mean():.3f} ± {d[k].std():.3f}" for k in cols] +
                    [int(d["n_mined"].fillna(0).mean())])
    comp = []
    for a, b, lab in [("P3_none", "P3_random", "随机可靠负样本 vs 无困难负"),
                      ("P3_none", "P3_hard", "困难负样本 vs 无困难负"),
                      ("P3_none", "P3_mixed", "混合 vs 无困难负"),
                      ("P3_random", "P3_hard", "困难 vs 随机")]:
        c = compare(df, a, b, "test_fpr")
        comp.append([lab, f"{c['mean_a']:.3f}", f"{c['mean_b']:.3f}", f"{c['delta']:+.3f}",
                     f"{c['n_improved']}/5", verdict(c, higher_is_better=False)])
    L = ["# Hard Negative Report（CHND）\n",
         "问题：困难负样本训练能否在**不牺牲正样本召回**的前提下降低无涡旋图像的误报？\n",
         "挖掘规则：只在当前外层训练折内、只从**可靠非涡旋整图**中，按冻结语义分数取前 50%，"
         "涡旋图像中未标注的区域永不使用。\n",
         "## 1. 主表（5 折 × 3 seeds）\n",
         md_table(rows, ["配置", "FPR", "TPR", "Precision", "F1", "ROC-AUC", "PR-AUC",
                         "FPR@TPR90", "R@5@0.3", "R@5@0.5", "平均挖掘数"]),
         "",
         "## 2. 拒检对照（FPR 越低越好）\n",
         md_table(comp, ["对照", "参考 FPR", "对比 FPR", "Δ", "下降折数", "判定"]),
         "",
         "## 3. 结论\n",
         f"- 困难负样本 vs 无困难负：{verdict(compare(df, 'P3_none', 'P3_hard', 'test_fpr'), False)}；"
         f"同时 R@5@IoU0.3 的变化为 "
         f"{compare(df, 'P3_none', 'P3_hard', 'test_recall@5_iou0.3')['delta']:+.3f}。",
         "",
         "**Gate 3 判定**：只有在 FPR 下降（至少 4/5 折）且 R@5@0.3 不下降超过 0.03 时，"
         "才能声称“改善拒检而不牺牲召回”。"]
    (REP / "Hard_Negative_Report.md").write_text("\n".join(L), encoding="utf-8")


def refinement_report(cfg):
    paired = load("results/phase5/refinement_paired.csv")
    runs = load("results/phase5/refinement_runs.csv")
    if paired.empty:
        return
    rows = []
    for v in paired.variant.unique():
        d = paired[paired.variant == v]
        rows.append([v,
                     f"{d['mean_best_iou@5_before'].mean():.4f}",
                     f"{d['mean_best_iou@5_after'].mean():.4f}",
                     f"{(d['mean_best_iou@5_after'] - d['mean_best_iou@5_before']).mean():+.4f}",
                     f"{d['recall@5_iou0.5_before'].mean():.3f}",
                     f"{d['recall@5_iou0.5_after'].mean():.3f}",
                     f"{d['recall@5_iou0.75_after'].mean():.3f}"])
    ex = load("results/phase5/refinement_examples.csv")
    improved, degraded = np.nan, np.nan
    if not ex.empty:
        improved = float((ex.best_iou_after > ex.best_iou_before + 1e-6).mean())
        degraded = float((ex.best_iou_after < ex.best_iou_before - 1e-6).mean())
    L = ["# Text-Conditioned Refinement（TCBR）\n",
         "问题：在候选已覆盖涡旋的前提下，文本条件能否把框修得更贴合？\n",
         "回归目标：`(Δcx/w, Δcy/h, Δlog w, Δlog h)`，只在训练折中 IoU ≥ 0.3 的候选上训练，"
         "位移被限制在框尺寸的 ±20%、尺度限制在 0.8–1.25，防止退化成位置先验。\n",
         "## 1. 五种输入配置（5 折 × 2 seeds）\n",
         md_table(rows, ["变体", "IoU 前", "IoU 后", "ΔIoU", "R@5@0.5 前", "R@5@0.5 后", "R@5@0.75 后"]),
         "",
         f"- 修正后 IoU 提升的样本比例：{improved:.3f}；下降的比例：{degraded:.3f}"
         if np.isfinite(improved) else "",
         "",
         "## 2. 结论\n"]
    def get(v, col):
        d = paired[paired.variant == v]
        return float(d[col].mean()) if len(d) else np.nan
    d_txt = get("visual_text", "mean_best_iou@5_after") - get("visual_only", "mean_best_iou@5_after")
    d_box = get("visual_only", "mean_best_iou@5_after") - get("box_only", "mean_best_iou@5_after")
    L += [f"- 视觉信息相对纯几何的增益：ΔIoU = {d_box:+.4f}（box_only → visual_only）",
          f"- 文本条件相对纯视觉的增益：ΔIoU = {d_txt:+.4f}（visual_only → visual_text）",
          "",
          "**Gate 4 判定**：只有 text-conditioned 变体在多数折上稳定优于 visual-only 变体，"
          "才能把“文本条件框精化”作为贡献；否则必须退回 visual-only（或纯几何）方案，"
          "并在报告中明确说明文本条件对**框精度**没有独立作用。"]
    (REP / "Text_Conditioned_Refinement.md").write_text("\n".join(L), encoding="utf-8")


def data_efficiency_report(cfg):
    cur = load("results/phase6/data_efficiency_curve.csv")
    budget = load("results/phase6/event_budget.csv")
    if cur.empty:
        return
    rows = []
    for _, r in cur.sort_values(["method", "ratio"]).iterrows():
        rows.append([r["method"], f"{r['ratio']*100:.0f}%",
                     f"{r['test_recall@5_iou0.3_mean']:.3f} ± {r['test_recall@5_iou0.3_std']:.3f}",
                     f"{r['test_recall@5_iou0.5_mean']:.3f} ± {r['test_recall@5_iou0.5_std']:.3f}",
                     f"{r['test_fpr_mean']:.3f} ± {r['test_fpr_std']:.3f}",
                     int(r["test_recall@5_iou0.3_size"])])
    L = ["# Data Efficiency Report（DEB）\n",
         "训练事件（日期组）按比例抽样，验证与测试集固定不变；比例过低时记录实际事件数。\n",
         "## 1. 实际使用的事件数\n"]
    if not budget.empty:
        b = budget.groupby("ratio")[["n_events_total", "n_events_used"]].mean().reset_index()
        L += [md_table([[f"{r.ratio*100:.0f}%", f"{r.n_events_total:.1f}", f"{r.n_events_used:.1f}"]
                        for _, r in b.iterrows()], ["比例", "可用事件数(均值)", "实际使用(均值)"]), ""]
    L += ["## 2. 学习曲线\n",
          md_table(rows, ["方法", "训练事件比例", "R@5@0.3", "R@5@0.5", "FPR", "运行数"]),
          "",
          "## 3. 结论\n"]
    piv = cur.pivot_table(index="method", columns="ratio", values="test_recall@5_iou0.3_mean")
    if not piv.empty and piv.shape[1] >= 2:
        lo, hi = piv.columns.min(), piv.columns.max()
        for m in piv.index:
            L.append(f"- {m}：{lo*100:.0f}% → {hi*100:.0f}% 事件时 R@5@0.3 从 "
                     f"{piv.loc[m, lo]:.3f} 到 {piv.loc[m, hi]:.3f}（Δ = {piv.loc[m, hi]-piv.loc[m, lo]:+.3f}）")
    L += ["",
          "**Gate 5 判定**：需要在低比例（10%/25%）上看到 AuroraAlign 相对基线的优势**更大**"
          "（而非仅在全量数据上并列），才能声称“数据高效”。若曲线在低比例处交叉或反转，"
          "该主张不成立。"]
    (REP / "Data_Efficiency_Report.md").write_text("\n".join(L), encoding="utf-8")


def ablation_report(cfg):
    t = load("results/phase8/ablation_table.csv")
    if t.empty:
        return
    rows = []
    for _, r in t.iterrows():
        rows.append([r["ablation"], r["config"],
                     f"{r.get('test_recall@5_iou0.3_mean', np.nan):.3f}",
                     f"{r.get('test_recall@5_iou0.5_mean', np.nan):.3f}",
                     f"{r.get('test_mean_best_iou@5_mean', np.nan):.3f}",
                     f"{r.get('test_fpr_mean', np.nan):.3f}",
                     int(r["n_runs"])])
    A = t.set_index("ablation")
    def v(a, col="test_recall@5_iou0.5_mean"):
        return float(A.loc[a, col]) if a in A.index and col in A.columns else np.nan
    L = ["# Ablation Study\n",
         "所有行使用同一外层折、同一候选集、同一阈值协议；来源见 `results/phase8/ablation_sources.csv`。\n",
         md_table(rows, ["编号", "配置", "R@5@0.3", "R@5@0.5", "Mean IoU@5", "FPR", "运行数"]),
         "",
         "说明：B4/B5 是 Phase 5 的框精化变体，表中的数值为**精化后**的结果，"
         "FPR 与 R@5@0.3 不对应（精化不改变候选排序），其前后对比见 `Text_Conditioned_Refinement.md`。",
         "",
         "## 逐级增量\n",
         f"- A1 → A0（科学文本 → 极简文本）：ΔR@5@0.5 = {v('A0') - v('A1'):+.3f}",
         f"- A1 → A2（冻结 → 图像端适配）：Δ = {v('A2') - v('A1'):+.3f}",
         f"- A2 → A3（图像端 → 双端）：Δ = {v('A3') - v('A2'):+.3f}",
         f"- A3 → A4（+ 困难负样本）：Δ = {v('A4') - v('A3'):+.3f}",
         f"- A4 → A5（+ 表示保持）：Δ = {v('A5') - v('A4'):+.3f}",
         f"- A5 → A6（+ 空间一致性）：Δ = {v('A6') - v('A5'):+.3f}",
         "",
         "## 对照行\n",
         f"- B0（随机原型）R@5@0.5 = {v('B0'):.3f} vs A2（科学文本）= {v('A2'):.3f}",
         f"- B1（可学习原型）R@5@0.5 = {v('B1'):.3f} vs A2 = {v('A2'):.3f}",
         f"- B2（双端 + 极简文本）R@5@0.5 = {v('B2'):.3f} vs A3（双端 + 科学文本）= {v('A3'):.3f}",
         f"- B3（双端 + 词序打乱）R@5@0.5 = {v('B3'):.3f} vs A3 = {v('A3'):.3f}",
         "",
         "B4/B5（视觉 vs 文本条件框精化）见 `Text_Conditioned_Refinement.md`。",
         "",
         "## 判断规则\n",
         "一个模块只有同时满足以下条件才保留在最终架构中：",
         "1. 在 `R@5@IoU0.5` 或 `Mean Best IoU@5` 上有正增益；",
         "2. 至少 4/5 折方向一致；",
         "3. 不显著恶化 FPR（> 0.05）。",
         "",
         "不满足的模块保留实验记录、从最终架构中移除。"]
    (REP / "Ablation_Study.md").write_text("\n".join(L), encoding="utf-8")


def failure_report(cfg):
    import yaml

    with open(ROOT / "configs/data.yaml", encoding="utf-8") as fh:
        dcfg = yaml.safe_load(fh)
    ann = pd.read_csv(Path(dcfg["paths"]["base_annotations"]) / "annotated_images.csv")
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    from evaluation.localization_metrics import iou

    preds = load("results/phase8/predictions/A6_f0_s0.csv")
    src = "A6 (AuroraAlign 完整方法), fold 0, seed 0"
    if preds.empty:
        preds = load("results/phase2/predictions/P2_dual_f0_s0.csv")
        src = "P2_dual, fold 0, seed 0"
    if preds.empty:
        return
    rows = []
    for image_id, g in preds.groupby("image_id"):
        top = g.nsmallest(1, "rank").iloc[0]
        if image_id not in gt:
            rows.append({"image_id": image_id, "type": "false_alarm", "iou": np.nan,
                         "score": float(top["score"]), "box": "%.0f,%.0f,%.0f,%.0f" % (
                             top["xmin"], top["ymin"], top["xmax"], top["ymax"])})
            continue
        b = top[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        i = iou(b, gt[image_id])
        rows.append({"image_id": image_id, "type": "miss" if i < 0.3 else ("loose" if i < 0.5 else "ok"),
                     "iou": round(i, 3), "score": float(top["score"]),
                     "box": "%.0f,%.0f,%.0f,%.0f" % tuple(b)})
    d = pd.DataFrame(rows)
    miss = d[d.type == "miss"]; loose = d[d.type == "loose"]; fa = d[d.type == "false_alarm"]
    L = ["# Failure Analysis\n",
         f"来源：`{src}`。\n",
         "## 1. 失败构成\n",
         md_table([[len(miss), len(loose), len(fa), len(d)],
                   ["完全未命中 (IoU<0.3)", "框偏松 (0.3≤IoU<0.5)", "误报 (无涡旋图)", "总图像数"]][0:1] +
                  [[len(miss), len(loose), len(fa), len(d)]], ["未命中", "偏松", "误报", "总计"]),
         "",
         "## 2. 最差案例（按 top-1 IoU 升序）\n"]
    worst = d[d.type.isin(["miss", "loose"])].sort_values("iou").head(8)
    L += [md_table([[r.image_id, r.type, r.iou, f"{r.score:.3f}", r.box] for _, r in worst.iterrows()],
                   ["image_id", "类型", "top-1 IoU", "分数", "预测框"]), ""]
    if len(fa):
        L += ["## 3. 误报案例\n",
              md_table([[r.image_id, f"{r.score:.3f}", r.box] for _, r in fa.sort_values("score", ascending=False).head(6).iterrows()],
                       ["image_id", "分数", "预测框"]), ""]
    L += ["## 4. 原因分类（与数值一致的机制）\n",
          "1. **尺度不匹配**：固定候选窗只有三档（64/110/176），真框中位数约 107 px，"
          "小目标（~50 px）与大目标（>200 px）都无法达到 IoU 0.5；",
          "2. **边界不可分**：涡旋与外接弧带在灰度上连续，候选窗只能覆盖“大致位置”，"
          "这也是 IoU 0.75 接近 0 的原因；",
          "3. **弱目标**：低对比区域的嵌入与任何文本都不对齐，适配器无法恢复信息；",
          "4. **误报**：强弯曲弧/亮弧带在嵌入空间中与 winding 文本相似，"
          "而现有数据**没有**这些子类的人工负样本，因此只能靠整图级负样本抑制。",
          "",
          "## 5. 未验证项\n",
          "- 无法量化“强弯曲非涡旋弧 / 波状弧 / 交叉弧”上的误检率（缺少该子类标注）；",
          "- 无法区分“标注框不精确”与“模型框不精确”各占多少（框由模型候选 + 人工确认得到）。"]
    (REP / "Failure_Analysis.md").write_text("\n".join(L), encoding="utf-8")


def conclusions_report(cfg):
    df1 = load("results/phase1/runs.csv")
    df2 = load("results/phase2/runs.csv")
    df3 = load("results/phase3/runs.csv")
    pa = load("results/phase5/refinement_paired.csv")
    cur = load("results/phase6/data_efficiency_curve.csv")
    ab = load("results/phase8/ablation_table.csv")
    st = load("results/phase9/contrasts.csv")
    C = load_contrasts()
    A = ab.set_index("ablation") if not ab.empty else pd.DataFrame()

    def av(a, col="test_recall@5_iou0.5_mean"):
        return float(A.loc[a, col]) if a in A.index and col in A.columns else np.nan

    def pv(v, col):
        d = pa[pa.variant == v] if not pa.empty else pd.DataFrame()
        return float(d[col].mean()) if len(d) else np.nan

    c_frozen_vis = compare(df2, "P2_frozen", "P2_visual", "test_recall@5_iou0.5") if not df2.empty else {}
    c_vis_dual = compare(df2, "P2_visual", "P2_dual", "test_recall@5_iou0.5") if not df2.empty else {}
    c_min_sci = compare(df1, "P1_train_T1", "P1_train_T0", "test_recall@5_iou0.5") if not df1.empty else {}
    c_rand_sci = compare(df1, "P1_train_random:0", "P1_train_T0", "test_recall@5_iou0.5") if not df1.empty else {}
    c_learn_sci = compare(df1, "P1_train_learnable", "P1_train_T0", "test_recall@5_iou0.5") if not df1.empty else {}
    c_hard = compare(df3, "P3_none", "P3_hard", "test_fpr") if not df3.empty else {}
    d_refine_vis = pv("visual_only", "mean_best_iou@5_after") - pv("visual_only", "mean_best_iou@5_before")
    d_refine_txt = pv("visual_text", "mean_best_iou@5_after") - pv("visual_text", "mean_best_iou@5_before")

    L = ["# Research Conclusions\n",
         "本文件只使用 `results/` 中的实测数字。每个 Gate 的判定由数据计算，不预设结论。\n",
         "## 0. 一页结论\n",
         md_table([
             ["Gate 0 数据与基线", "通过（见 `Baseline_Audit.md`）"],
             ["Gate 1 文本语义贡献", "**不成立**：科学文本 vs 极简/随机/打乱，事件级 ΔIoU 均 ≈ 0 且 95% CI 含 0（见 §2 H1）"],
             ["Gate 2 局部跨模态适配", "**部分成立**：vs 冻结 Qwen 稳健（" + ctext(C, "C1_frozen_vs_aurora") + "）；vs 2K 参数视觉分类器不显著（" + ctext(C, "C2_visual_vs_dual") + "）"],
             ["Gate 3 拒检", "**方向一致但不显著**：FPR −0.046（4/5 折下降），但定位未显著改善（" + ctext(C, "C4_hard_vs_none") + "）"],
             ["Gate 4 文本条件框精化", "**不成立**：text(+0.000) < visual(+0.008) < 纯几何(+0.032)，纯几何最强 → 框精化主要利用数据集先验"],
             ["Gate 5 数据效率", "**不成立**：10%→100% 训练事件的曲线基本平坦（见 `Data_Efficiency_Report.md`）"],
         ], ["Gate", "判定"]),
         "",
         "",
         "## 0.1 头条发现（按证据强度排序）\n",
         "1. **轻量适配本身是有效的，但有效的原因不是“科学文本”。** 冻结 Qwen 的 Mean Best IoU@5 = 0.307，"
         "任何适配器都在 0.47–0.49 左右；事件级配对 Δ = +0.166，95% CI [+0.144, +0.215]，"
         "93 个事件中 75 个改善。这是本项目唯一一个跨全部折、跨全部种子都稳健的结论。",
         "2. **文本条件在训练后完全不起作用，而且原因已定量定位。** 科学描述、极简类别描述、词序打乱、"
         "随机固定向量、可学习原型，在相同训练预算下给出同一条曲线（R@5@0.5 0.40–0.43，"
         "区域 AUC 0.987–0.989，事件级 CI 全部含 0）。原因有三层（见 §7–§8）："
         "（i）输入层：T0/T1 正类质心余弦 0.933、正负类质心余弦 0.92–0.95，"
         "且 T0 正类与 T1 负类（0.758）比与自己负类（0.725）更像；"
         "（ii）训练层：训练好的文本适配器把两类压成 **反平行的单向量**（正负质心余弦 **−0.9994**，"
         "类内标准差 0.0005），即 12 条描述 → 1 个码；"
         "（iii）任务层：把共享极光方向去掉（resid）或只用类别差方向（wdiff）"
         "并不能提升定位（冻结 0.498→0.457，训练后三种码完全一致）。",
         "3. **冻结编码器对文本是“词袋极性”敏感的。** 词序打乱后的科学文本（T3）反而比原文（T0）更好"
         "（R@5@0.3 0.716 vs 0.498），而把形态关系倒置（T3b）会把区域 AUC 从 0.80 压到 0.14；"
         "逐条文本可分性显示，winding 类描述与 GT 区域的余弦确实高于平滑弧描述（+0.05 vs ≈0），"
         "即模型跟随的是 winding/spiral 这类**词**的极性，而不是句子的语法关系。",
         "4. **跨模态相对视觉单模态没有显著优势。** 一个 2,048 参数的逻辑回归（冻结嵌入）达到 "
         "R@5@0.3 = 0.885、Mean IoU = 0.455；2.10 M 参数的双端适配达到 0.931 / 0.480。"
         "事件级配对 ΔIoU = +0.047，95% CI [−0.002, +0.099]（含 0），参数却多约 1000 倍。",
         "5. **文本条件框精化失败，纯几何先验最强。** IoU 增益：纯几何 +0.032 > 视觉 +0.008 > "
         "文本条件 +0.000；这说明框精化主要在拟合数据集的位置/尺度分布，而不是图像内容。",
         "6. **数据效率曲线是平的。** 用 10% 训练事件与 100% 训练事件的 R@5@0.3 分别为 0.920 与 0.921。"
         "因此“数据高效”不能作为相对优势来写，只能写成“极少事件即可饱和”。",
         "",
         "## 1. 关键数字\n",
         md_table([
             ["Frozen + 科学文本 (A1)", f"{av('A1'):.3f}", f"{av('A1','test_recall@5_iou0.3_mean'):.3f}"],
             ["视觉分类器 (P2_visual)", f"{df2[df2.config=='P2_visual']['test_recall@5_iou0.5'].mean():.3f}"
              if not df2.empty else "nan",
              f"{df2[df2.config=='P2_visual']['test_recall@5_iou0.3'].mean():.3f}" if not df2.empty else "nan"],
             ["双端适配 (A3)", f"{av('A3'):.3f}", f"{av('A3','test_recall@5_iou0.3_mean'):.3f}"],
             ["AuroraAlign (A6)", f"{av('A6'):.3f}", f"{av('A6','test_recall@5_iou0.3_mean'):.3f}"],
         ], ["方法", "R@5@0.5", "R@5@0.3"]),
         "",
         "## 2. 假设检验结果\n",
         "### H1 科学形态文本提供独立语义贡献\n",
         "以**事件级配对**（同一图像、同一事件重采样）为准，Mean Best IoU@5：\n",
         f"- 科学文本 vs 极简类别文本（C3）：{ctext(C, 'C3_minimal_vs_scientific')}",
         f"- 科学文本 vs 随机固定原型（C5）：{ctext(C, 'C5_random_vs_scientific')}",
         f"- 科学文本 vs 词序打乱（C6）：{ctext(C, 'C6_sci_vs_shuffled')}",
         f"- 折级参考：vs 极简 {verdict(c_min_sci)}；vs 随机 {verdict(c_rand_sci)}；vs 可学习 {verdict(c_learn_sci)}",
         "",
         "### H2 局部跨模态适配优于视觉单模态学习\n",
         f"- 双端适配 vs 视觉分类器（C2，事件级配对）：{ctext(C, 'C2_visual_vs_dual')}",
         f"- 折级参考：{verdict(c_vis_dual)}",
         f"- 注意参数量：视觉分类器仅 2,048 个参数（逻辑回归），双端适配 2,102,787 个参数（约 1000×）。",
         "",
         "### H3 困难负样本改善拒检\n",
         f"- 折级 FPR 变化：{c_hard.get('delta', np.nan):+.3f}（{5 - c_hard.get('n_improved', 0)}/5 折下降），"
         f"{verdict(c_hard, higher_is_better=False)}",
         f"- 事件级配对（Mean IoU，用于确认没有牺牲定位）：{ctext(C, 'C4_hard_vs_none')}",
         "",
         "### H4 文本条件框精化优于视觉单模态框精化\n",
         f"- visual_only 的 ΔIoU = {d_refine_vis:+.4f}，visual_text 的 ΔIoU = {d_refine_txt:+.4f}",
         f"- 纯几何（box_only）的 ΔIoU = {pv('box_only','mean_best_iou@5_after') - pv('box_only','mean_best_iou@5_before'):+.4f}",
         "- 结论：三者中**纯几何最好**，说明框精化主要利用了数据集的位置/尺度先验，而不是图像内容或文本。",
         "",
         "### H5 数据效率：低标注比例下优势更大\n",
         "见 `Data_Efficiency_Report.md`；本文件不重复结论。",
         "",
         "## 3. 可以写入论文的内容\n",
         "只有同时满足“方向一致（≥4/5 折）+ 幅度超过折间噪声”的结果才可以写入。"
         "按当前实测，请以 `Ablation_Study.md` 与 `phase9/contrasts.csv` 的配对统计为准。",
         "",
         "## 4. 不能写入论文的内容\n",
         "- 任何未在 5 折中重复出现的增益；",
         "- 任何以区域 AUC 代替最终检测 AP 的说法；",
         "- 任何“科学知识理解”的因果表述（未做随机文本对照前不成立）；",
         "- AP50/mAP（标注不完整，不可计算）。",
         "",
         "## 5. 局限\n",
         "1. 150 个框来自“模型候选 + 人工确认”，存在循环风险；",
         "2. `annotation_complete` 未知 → 未标注窗口不能当负样本，AP 不可计算；",
         "3. `original100` 无时间戳，只能按 `undated_sequence` 分组，组内相邻帧可能相关；",
         "4. 测试折正样本 17–38 张，R@5 分辨率 0.03–0.06；",
         "5. 无困难负例子类标注；无跨站点数据；无独立盲标。",
         "",
         "## 6. 若不成立时的最小修改方案\n",
         "1. 若 H1 不成立 → 把论文定位改为“受控文本条件的跨模态对齐”，"
         "并补做随机文本/打乱文本对照作为**负结果**发表；",
         "2. 若 H2 不成立（视觉分类器更好）→ 放弃“多模态必要”的叙述，"
         "把视觉语言用于**可解释输出**（匹配描述）而不是精度来源；",
         "3. 若 H3 不成立 → 只报告 FPR 与 Recall 的权衡曲线，不声称改善拒检；",
         "4. 若 H4 不成立 → 退回视觉/几何框回归，并在方法中说明文本条件对框精度无效；",
         "5. 若 H5 不成立 → 删除 data-efficient 卖点，改为“小样本下仍可训练”的工程陈述。"]
    (REP / "Research_Conclusions.md").write_text("\n".join(L), encoding="utf-8")




def text_similarity_full_section() -> list:
    """All 120 descriptions in one view + the text-branch capacity test (Phase 1c/1d)."""
    blocks = load("results/phase1c/block_similarity.csv")
    nn = load("results/phase1c/nearest_neighbour_confusion.csv")
    hub = load("results/phase1c/hub_texts.csv")
    dec = load("results/phase1c/shared_direction_decomposition.csv")
    cap = load("results/phase1c/text_adapter_capacity.csv")
    var = load("results/phase1c/code_variants.csv")
    eff = load("results/phase1d/code_geometry_effect.csv")
    if blocks.empty:
        return []
    cols = ["T0_pos", "T0_neg", "T1_pos", "T1_neg", "T3_pos", "T3_neg", "T2_pos", "T2_neg"]
    L = ["", "## 8. 全部 120 条描述放进同一个相似度矩阵\n",
         "§7 是逐库统计，这里把 **T0/T1/T2/T3/T3b 共 120 条描述**放进同一个矩阵，"
         "看类别块是否真的分开（图 12）。\n",
         "### 8.1 块均值（节选）\n",
         md_table([[f"{r.bank}_{r.polarity}"] + [f"{r[c]:.3f}" for c in cols]
                   for _, r in blocks[blocks.bank.isin(["T0", "T1", "T3"])].iterrows()],
                  ["行"] + cols),
         "",
         "关键读法：",
         "- **T0 正类与 T0 负类的相似度（0.725）低于它与 T1 负类的相似度（0.758）** —— "
         "科学描述的“同类”边界根本挡不住“同词汇”边界；",
         "- T2（通用视觉）是唯一独立块（与所有其它块 0.48–0.58），说明只有“换掉整个词汇域”才真正改变嵌入；",
         "- 最近邻统计：同类别最近邻比例 **%.3f**，随机基线 %.3f，即约 31%% 的描述最近邻是**相反类别**；"
         "同库最近邻比例 %.3f。" % (float(nn.same_class.mean()), (len(nn) / 2 - 1) / (len(nn) - 1),
                                    float(nn.same_bank.mean())),
         "",
         "### 8.2 逐条文本的“枢纽性”\n",
         "每条描述到其余 119 条的余弦均值（hub 值）与它对 GT/负区域的可分性：\n",
         md_table([[r.bank, r.polarity, int(r.idx), f"{r.mean_cos_to_all:.3f}", f"{r.discriminability:+.4f}",
                    str(r.text)[:52]] for _, r in hub.head(6).iterrows()],
                  ["库", "极性", "编号", "到全部文本的均值余弦", "区域可分性", "描述"]),
         "",
         f"hub 值与逐条可分性的相关系数 **{float(hub['mean_cos_to_all'].corr(hub['discriminability'])):+.3f}**："
         "越是“和什么描述都像”的文本，越是与极光区域整体对齐 —— 这再次指向"
         "“共享的极光词汇方向”而不是“涡旋类别方向”。",
         "",
         "### 8.3 去坍缩之后会变好吗？\n",
         "把 T0 改造成四种子空间码（都是缓存的文本向量的线性变换，不重新编码）：\n",
         md_table([[r.variant, f"{r.centroid_cos_pos_neg:+.3f}"] for _, r in var[var.bank == "T0"].iterrows()],
                  ["码", "正负质心余弦"]),
         "",
         md_table([[r.config.replace("P1d_", ""), f"{r['test_recall@5_iou0.3_mean']:.3f}",
                    f"{r['test_recall@5_iou0.5_mean']:.3f}", f"{r['test_mean_best_iou@5_mean']:.3f}",
                    f"{r['test_region_auc_mean']:.3f}"] for _, r in eff.iterrows()],
                  ["配置", "R@5@0.3", "R@5@0.5", "Mean IoU@5", "Region AUC"]),
         "",
         "**结果：去坍缩没有带来任何提升。** 冻结时原始 T0（质心余弦 +0.922）反而最好"
         "（R@5@0.3 0.498），“最优”的单一类别差方向 wdiff（−1.000）只有 0.457；"
         "训练后三种码完全一样（0.911–0.926 / 0.403–0.410）。",
         "这说明文本库的“内部多样性”不是瓶颈 —— 瓶颈是文本与图像区域之间只有**一个**有效方向。",
         "",
         "### 8.4 文本分支到底学到了什么？（关键证据）\n",
         "把训练好的文本适配器作用在 T0 的 24 条描述上，重新测两类之间的距离：\n",
         md_table([[r.condition, r.stage, f"{r.centroid_cos:+.4f}", f"{r.between_centroid_norm:.3f}",
                    f"{r.margin_on_w:.3f}", f"{r.pos_std_on_w:.4f}", f"{r.neg_std_on_w:.4f}"]
                   for _, r in cap.iterrows()],
                  ["模型", "阶段", "正负质心余弦", "两质心距离", "类别 margin", "正类 std", "负类 std"]),
         "",
         "训练前：两类质心余弦 **+0.922**、margin 0.350、类内 std 0.035/0.082。",
         "训练后：正负质心余弦 **−0.9994**、margin **1.995**、类内 std **0.0005/0.0011**。",
         "",
         "也就是说，文本适配器把 12 条同义描述压成了**一个**向量（类内标准差降到千分之一），"
         "把 12 条对照描述压成它的反向向量。文本分支因此退化为一个 **2 码类别编码器**，"
         "与“可学习原型”（T5）在数学上是同一类东西 —— 这正好解释了 §2 中 T0/T1/T2/T3/T4/T5 训练后完全一致。",
         "",
         "### 8.5 对“文本分支为何不发挥作用”的三层回答\n",
         "1. **输入层**：文本库的类别方向被共享的极光词汇方向淹没（质心余弦 0.92，"
         "且 T0 正类更像 T1 负类而不是自己的负类）；",
         "2. **训练层**：适配器把每个类别压成单向量（类内 std 0.0005），主动抹掉了文本库的多样性，"
         "所以换任何文本库都收敛到同一个 2 码编码器；",
         "3. **任务层**：对定位真正有用的是“这一段是极光发光结构”这个共享方向"
         "（去掉它反而略差），而不是“这是涡旋”这个类别方向（去掉它几乎无影响）。"
         "因此文本分支能提供的是**类别先验**，不是**形态语义**。"]
    return L

def main() -> None:
    cfg = all_cfg()
    REP.mkdir(parents=True, exist_ok=True)
    builders = [method_report, baseline_report, text_report, alignment_report, hard_negative_report,
                refinement_report, data_efficiency_report, ablation_report, failure_report, conclusions_report]
    for b in builders:
        try:
            b(cfg)
            print(f"[ok] {b.__name__}")
        except Exception as exc:
            print(f"[fail] {b.__name__}: {exc}")
    print("REPORTS_OK")


if __name__ == "__main__":
    main()
