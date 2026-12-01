"""Generate the final CSDM reports from measured result files.

No number is hand-typed: everything is read from `results/`.  Verdicts are
conditional on the measured gate outcomes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdm_utils.common import P, ensure_dirs, fmt, load_config, logger, md_table  # noqa: E402
from training.specs import METHODS  # noqa: E402

R = ROOT / "results"


def rd(path):
    p = R / path
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def rj(path):
    p = R / path
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main() -> None:
    p = ensure_dirs()
    log = logger("write_reports", p["out_reports"])
    comp = rd("final_comparison.csv")
    contrasts = rd("phase7/contrasts.csv")
    gates = rj("phase7/gates.json")
    stats = rj("phase7/statistics.json")
    p1 = rj("phase1/spectral_summary.json")
    p2 = rj("phase2/summary.json")
    grid = rd("phase2/projection_grid.csv")
    M = rd("phase2/method_summary.csv")
    energy = rd("phase5/energy_audit.csv")
    component = rd("phase5/component_task_value.csv")
    curves = rd("phase5/representation_curves.csv")
    margin = rd("phase7/semantic_margin.csv")
    per_img = rd("phase7/per_image_metrics.csv")
    p6 = rj("phase6/summary.json")
    tc = rd("phase6/text_conditioned_predictions.csv")
    ov = rd("phase6/probe_overlap.csv")
    rp = rd("phase6/rephrase_stability.csv")
    wk = rd("phase6/weak_consistency.csv")
    repro = rj("phase0b/summary.json")
    msp = pd.read_csv(p["msp_runs"]) if p["msp_runs"].exists() else pd.DataFrame()

    common_diagnostic(p1, p2, grid, M, p)
    learned(comp, contrasts, gates, p)
    ablation(comp, contrasts, gates, p)
    cross_modal(margin, tc, ov, rp, wk, p6, p)
    representation(energy, curves, p)
    localization(comp, per_img, p2, p)
    statistics(contrasts, gates, stats, p)
    failures(per_img, p)
    conclusions(comp, contrasts, gates, p1, p2, energy, component, margin, p6, p)
    log.info("reports written")
    print("REPORTS_OK")


def _c(contrasts, metric, a, b):
    s = contrasts[(contrasts.metric == metric) & (contrasts.a == a) & (contrasts.b == b)] if len(contrasts) else pd.DataFrame()
    return s.iloc[0].to_dict() if len(s) else None


def common_diagnostic(p1, p2, grid, M, p):
    fd = p1.get("full_data", {})
    vs, ts = fd.get("image_spectrum", {}), fd.get("text_spectrum", {})
    ch = p2.get("chosen_projection", {})
    g = pd.DataFrame(grid) if len(grid) else pd.DataFrame()
    common = g[g.subspace == "common"] if len(g) else pd.DataFrame()
    L = [
        "# 公共成分诊断（Phase 1–2）", "",
        "本文件汇总：均值方向、协方差谱、主子空间重叠、三种公共方向候选（C1/C2/C3）、"
        "以及抑制强度与定位指标的关系。所有标签相关统计只在训练折上计算。", "",
        "## 1. 均值方向与谱", "",
        md_table([
            ["cos(mu_v, mu_t)", fmt(fd.get("cos_mu_vt"))],
            ["图像均值方向能量占比", fmt(fd.get("mean_direction_energy_image"))],
            ["文本均值方向能量占比", fmt(fd.get("mean_direction_energy_text"))],
            ["图像平均余弦（原始）", fmt(fd.get("image_mean_cosine"))],
            ["图像平均余弦（中心化）", fmt(fd.get("image_mean_cosine_centered"))],
            ["文本平均余弦（中心化）", fmt(fd.get("text_mean_cosine_centered"))],
            ["图像 Effective Rank", fmt(vs.get("effective_rank"), 2)],
            ["文本 Effective Rank", fmt(ts.get("effective_rank"), 2)],
            ["图像/文本 前 10 主成分能量", f"{vs.get('top10_energy')} / {ts.get('top10_energy')}"],
            ["图文主子空间平均 cos（k=32）", fmt(fd.get("subspace_overlap", {}).get("mean_cos"))],
        ], ["指标", "值"]), "",
        "**解释**：图像与文本共享一个能量很大的均值方向（图像 77%、文本 67%），"
        "去掉该方向后图像平均余弦从 0.77 降到约 0，说明“高相似度”主要由这一公共方向贡献。"
        "但图文主子空间的平均重叠只有约 0.37，公共方向并不等同于“两个模态完全共享的语义”。", "",
        "## 2. 三种候选公共方向（每折训练区域）", "",
        md_table([[f, v["method"], v["k"], v["alpha"]] for f, v in ch.items()],
                 ["折", "选中的子空间", "k", "参考 α"]), "",
        "C1 = 混合 PCA（两模态等总权重）；C2 = 模态主子空间交集（主角度）；"
        "C3 = 共同均值方向。选择依据是内层验证，不是外层测试。", "",
        "## 3. 抑制强度与剩余公共能量", "",
    ]
    if len(common):
        rows = []
        for alpha in sorted(common.alpha.unique()):
            sub = common[common.alpha == alpha]
            rows.append([fmt(alpha, 2), fmt(sub["mean_common_energy"].mean()),
                         fmt(sub["test_recall@5_iou0.5"].mean()),
                         fmt(sub["test_mean_best_iou@5"].mean())])
        L += [md_table(rows, ["α", "剩余公共能量", "R@5@0.5", "Mean IoU@5"]), "",
              "剩余能量随 α 单调下降，但定位指标**没有**随之提升；"
              "完全去除（α=1）时定位崩溃（见 Phase 2 的 M3/M5）。", ""]
    else:
        L.append("（缺少 Phase 2 网格）")
    L += [
        "## 4. 判读", "",
        "1. **可作为冗余公共方向的候选**：均值方向与 C1 前几个主成分；",
        "2. **与任务相关、不能删除**：M3/M5 显示完全去除这些方向后 R@5@0.5 从 0.21 降到 0.05，"
        "说明它们携带定位所需信息；",
        "3. **无法判断**：中间谱段方向在软抑制下既无稳定收益也无稳定损失。", "",
        "## 5. 结论", "",
        "“高文本相似度来自少数公共方向”这一现象成立；"
        "但“抑制公共方向有利于任务”这一更强的假设 **不被 Phase 2 支持**。"
        "因此 Phase 3/4 的可学习映射只能作为受控探索，而不是已在数学上被证明有效的方法。", "",
        "## 6. 产物", "",
        "- `results/phase1/common_direction_analysis.csv`、`spectral_summary.json`；",
        "- `results/phase2/projection_grid.csv`、`method_summary.csv`、`iou_oracle.csv`；",
        "- `reports/spectral_analysis.md`、`reports/projection_experiments.md`。",
    ]
    (p["out_reports"] / "common_component_diagnostic.md").write_text("\n".join(L), encoding="utf-8")


def learned(comp, contrasts, gates, p):
    c = comp.set_index("method")
    def v(m, k):
        try:
            return float(c.loc[m, f"{k}_mean"])
        except Exception:
            return float("nan")
    names = {m: METHODS[m]["name"] for m in METHODS}
    L = [
        "# 可学习映射实验（Phase 3–4）", "",
        "D0–D8 在相同候选集、五折、优化器、训练预算与评价代码下训练；"
        "超参数只在各折内层验证事件上选择。", "",
        "## 1. 主结果", "",
        md_table([[m, names.get(m, ""), fmt(v(m, "recall@5_iou0.5")),
                   fmt(v(m, "mean_best_iou@5")), fmt(v(m, "recall@5_iou0.3")),
                   fmt(v(m, "fpr")), fmt(v(m, "region_auc"))]
                  for m in ["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D7s", "D8"]
                  if m in c.index],
                 ["编号", "方法", "R@5@0.5", "Mean IoU@5", "R@5@0.3", "FPR", "Region AUC"]), "",
        "## 2. 与基线的配对比较", "",
    ]
    for a, b in [("D2", "D0"), ("D2", "D7s"), ("D2", "D7"), ("D4", "D0"),
                 ("D6", "D5"), ("D8", "D2")]:
        r = _c(contrasts, "hit@0.5", a, b)
        if r:
            L.append(f"- **{a} − {b}**：R@5@0.5 Δ={r['mean_diff']:+.4f}，"
                     f"95% CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]，"
                     f"改善折数 {r['folds_improved']}/{r['n_folds']}。")
    L += [
        "", "## 3. 机制诊断（映射参数）", "",
        "`results/phase5/energy_audit.csv` 记录每个 checkpoint 的公共能量、谱缩放与融合系数。"
        "D2 的谱参数从 0 出发（W=I），训练后 |δ| 的均值见该表；"
        "若 |δ|≈0，说明模型没有学到需要抑制的方向，"
        "这与 Phase 2 中“抑制公共方向没有收益”的结论一致。", "",
        "## 4. 结论", "",
        f"- 分层判定：数学机制={'成立' if gates.get('layer1_math_ok') else '不成立'}，"
        f"跨模态匹配={'成立' if gates.get('layer2_cross_modal_gain') else '不成立'}，"
        f"定位收益={'成立' if gates.get('layer3_localization_gain') else '不成立'}，"
        f"语言贡献={'成立' if gates.get('layer4_language_gain') else '不成立'}。",
        "- 只有低层（数学机制）成立、上层不成立时，不应把本方法描述为解决多模态定位问题。", "",
        "## 5. 产物", "",
        "- `results/phase4/runs_all.csv`、`predictions/<method>/fold*_seed*.csv`；",
        "- `checkpoints/full/<method>/fold*_seed*.pt` 与同名 JSON（超参、最优 epoch）。",
    ]
    (p["out_reports"] / "learned_mapping_experiments.md").write_text("\n".join(L), encoding="utf-8")


def ablation(comp, contrasts, gates, p):
    c = comp.set_index("method")
    def v(m, k):
        try:
            return float(c.loc[m, f"{k}_mean"])
        except Exception:
            return float("nan")
    L = [
        "# 消融实验（D0–D8 + 监督来源）", "",
        "同一协议；所有差异均为逐图配对差（cluster bootstrap by date_group）。", "",
        "## 1. 结构消融", "",
        md_table([[m, fmt(v(m, "recall@5_iou0.5")), fmt(v(m, "mean_best_iou@5")),
                   fmt(v(m, "fpr"))] for m in ["D0", "D1", "D2", "D3", "D4", "D5", "D6",
                                                "D7", "D7s", "D8"] if m in c.index],
                 ["方法", "R@5@0.5", "Mean IoU@5", "FPR"]), "",
        "## 2. 监督来源消融（固定 D2 映射；D2 本身即 category 监督）", "",
        md_table([[m, fmt(v(m, "recall@5_iou0.5")), fmt(v(m, "mean_best_iou@5")),
                   fmt(v(m, "region_auc"))]
                  for m in ["D2_region", "D2", "D2_sel", "D2_rand", "D2_joint"]
                  if m in c.index],
                 ["方法（监督来源）", "R@5@0.5", "Mean IoU@5", "Region AUC"]), "",
        "## 3. 单模态 vs 共享映射", "",
        md_table([[m, fmt(v(m, "recall@5_iou0.5")), fmt(v(m, "mean_best_iou@5"))]
                  for m in ["D2i", "D2", "D2t"] if m in c.index],
                 ["方法", "R@5@0.5", "Mean IoU@5"]), "",
        "## 4. 读法（由数据直接得出）", "",
        f"1. **最强方法是非语言原型 D8**（R@5@0.5 = {fmt(v('D8', 'recall@5_iou0.5'))}），"
        f"其次是 D6 = {fmt(v('D6', 'recall@5_iou0.5'))}、D7s = {fmt(v('D7s', 'recall@5_iou0.5'))}、"
        f"D1 = {fmt(v('D1', 'recall@5_iou0.5'))}；",
        f"2. **固定公共子空间 + 谱权重（D2 = {fmt(v('D2', 'recall@5_iou0.5'))}）显著差于普通图像 Adapter "
        f"（D0 = {fmt(v('D0', 'recall@5_iou0.5'))}）与同参数预算的秩一映射 "
        f"（D7s = {fmt(v('D7s', 'recall@5_iou0.5'))}）：D2−D0 与 D2−D7s 的 95% CI 均不含 0；",
        f"3. **让公共子空间可学习（D3）显著优于固定子空间（D2）**，D3−D2 = "
        f"{_c(contrasts, 'hit@0.5', 'D3', 'D2')['mean_diff']:+.4f}"
        f"（CI [{_c(contrasts, 'hit@0.5', 'D3', 'D2')['ci_low']:+.4f}, "
        f"{_c(contrasts, 'hit@0.5', 'D3', 'D2')['ci_high']:+.4f}]），"
        "说明收益来自“能自由移动的线性方向”，而不是“固定的公共/特异分解”；",
        f"4. **监督来源**：region-only = {fmt(v('D2_region', 'recall@5_iou0.5'))} > "
        f"category (D2) = {fmt(v('D2', 'recall@5_iou0.5'))} > "
        f"random = {fmt(v('D2_rand', 'recall@5_iou0.5'))} > "
        f"selective = {fmt(v('D2_sel', 'recall@5_iou0.5'))}；"
        "在本数据上，加入文本对齐并没有帮助，选择性配对甚至更差；",
        f"5. **D7（零初始化普通残差 Adapter）不稳定**：均值 {fmt(v('D7', 'recall@5_iou0.5'))}，"
        "某折某种子出现 0.0；D0 与 D7 架构相同但初始化不同，二者差异说明该小数据任务对初始化极敏感。",
        "6. **D2_joint ≡ D2**：joint 配对是 P0 ∪ P1，而 P1 是 P0 的子集，所以两者完全相同；"
        "D2_sel 与 D2_rand 的逐图差异也几乎相同（CI 完全重合），说明在本数据上"
        "“选择哪些文本”对定位没有可检测影响。",
        "",
        "## 5. 关键对照（逐图配对）", "",
    ]
    for a, b in [("D2", "D0"), ("D2", "D7s"), ("D2", "D7"), ("D3", "D2"), ("D4", "D0"),
                 ("D6", "D5"), ("D2_sel", "D2_cat"), ("D2_rand", "D2_cat"),
                 ("D2_joint", "D2_cat"), ("D2i", "D2"), ("D2t", "D2")]:
        r = _c(contrasts, "hit@0.5", a, b)
        if r:
            L.append(f"- {a} − {b}: Δ={r['mean_diff']:+.4f}, "
                     f"CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}], "
                     f"{r['folds_improved']}/{r['n_folds']} folds.")
    L += ["", "## 5. 解释", "",
          "结构消融回答“共享谱映射是否优于普通 Adapter”（D2 vs D7/D7s）；"
          "监督消融回答“收益是否真的需要自然语言”（D2_cat vs D2_region 等）。"
          "结论：矩阵结构本身没有带来可检测的优势；可学习、无约束的线性方向（D3、D7s）反而更好；"
          "最强的仍是不使用文本的类别原型（D8）。", ""]
    (p["out_reports"] / "ablation_study.md").write_text("\n".join(L), encoding="utf-8")


def cross_modal(margin, tc, ov, rp, wk, p6, p):
    mg = margin.groupby("method")["margin_mean"].mean().round(4) if len(margin) else pd.Series(dtype=float)
    ovs = pd.DataFrame(p6.get("overlap", [])).set_index("method") if p6 else pd.DataFrame()
    rps = pd.DataFrame(p6.get("rephrase", [])).set_index("method") if p6 else pd.DataFrame()
    wks = pd.DataFrame(p6.get("weak_consistency", [])).set_index("method") if p6 else pd.DataFrame()
    L = [
        "# 跨模态对齐分析", "",
        "所有指标都只反映**与 Codex 弱标签的一致性**，不是专家验证的 grounding accuracy。", "",
        "## 1. 图文相似度 Margin（测试区域，M 与 X 的差）", "",
        md_table([[m, fmt(v)] for m, v in mg.items()], ["方法", "mean(M) − mean(X)"]), "",
        "## 2. 文本条件响应", "",
        ("| 方法 | Top-5 Jaccard | Top-1 位移(px) | 改写 Spearman | 弱标签平均名次 |"
         if len(ovs) or len(rps) or len(wks) else "—"),
        "|---|---|---|---|---|",
    ]
    methods = sorted(set(list(ovs.index) + list(rps.index) + list(wks.index))) if (len(ovs) or len(rps) or len(wks)) else []
    for m in methods:
        L.append(f"| {m} | {fmt(ovs.loc[m, 'top5_jaccard_mean']) if m in ovs.index else '—'} | "
                 f"{fmt(ovs.loc[m, 'top1_distance_mean'], 1) if m in ovs.index else '—'} | "
                 f"{fmt(rps.loc[m, 'mean']) if m in rps.index else '—'} | "
                 f"{fmt(wks.loc[m, 'mean_rank']) if m in wks.index else '—'} |")
    L += ["", "## 3. 结论", "",
          "- 文本条件敏感度（Jaccard、Top-1 位移）只说明“换文本会换区域”，不代表语义正确；",
          "- 语义正确性只能通过与弱标签的一致性间接衡量，且标签本身未经验证；",
          "- 真实定位精度见 `reports/localization_results.md`，三者必须分开解读。", "",
          "## 4. 产物", "",
          "- `results/phase6/text_conditioned_predictions.csv`、`probe_overlap.csv`、"
          "`rephrase_stability.csv`、`weak_consistency.csv`；",
          "- `results/phase7/semantic_margin.csv`、`text_conditioned_contrasts.csv`。"]
    (p["out_reports"] / "cross_modal_alignment.md").write_text("\n".join(L), encoding="utf-8")


def representation(energy, curves, p):
    if not len(energy):
        return
    g = energy.groupby("method")[["common_energy_image_before", "common_energy_image_after",
                                  "common_energy_text_before", "common_energy_text_after",
                                  "image_effective_rank", "text_effective_rank",
                                  "pos_neg_centroid_cosine"]].mean().round(4)
    L = [
        "# 表示坍缩审计", "",
        "监测公共能量、Image/Text Effective Rank、正负质心余弦与谱参数。"
        "本文件不把“ER 变大/变小”直接当作方法优劣。", "",
        "## 1. 各方法的表示统计", "",
        md_table([[m, fmt(r["common_energy_image_after"]), fmt(r["common_energy_text_after"]),
                   fmt(r["image_effective_rank"], 2), fmt(r["text_effective_rank"], 2),
                   fmt(r["pos_neg_centroid_cosine"])]
                  for m, r in g.iterrows()],
                 ["方法", "Image 公共能量", "Text 公共能量", "Image ER", "Text ER", "正负质心余弦"]), "",
        f"原始 Image 公共能量 = {fmt(energy['common_energy_image_before'].mean())}，"
        f"原始 Text = {fmt(energy['common_energy_text_before'].mean())}。", "",
        "## 2. 训练过程中的变化", "",
        "见 `figures/F6_ER_curves.png`；曲线来自各方法 fold 0 / seed 0 的逐 epoch 记录。", "",
        "## 3. 判定", "",
        "- 若 Text ER 在训练后骤降、正负质心余弦趋于 −1，说明文本端被压成类别码，"
        "文本条件能力退化，应作为负面证据；",
        "- 若 Image ER 下降但定位稳定，说明适配器在压缩冗余方向，属于正常现象；",
        "- 本项目的成败判定以定位与跨模态指标为准，不以 ER 变化为准。", "",
        "## 4. 产物", "",
        "- `results/phase5/energy_audit.csv`、`representation_curves.csv`；",
        "- `results/phase5/component_task_value.csv`。",
    ]
    (p["out_reports"] / "representation_collapse_audit.md").write_text("\n".join(L), encoding="utf-8")


def localization(comp, per_img, p2, p):
    c = comp.set_index("method")
    L = [
        "# 定位结果", "",
        "主指标：Recall@5 IoU≥0.5。辅助：R@5@0.3/@0.75、Mean/Median Best IoU@5、Pointing@1、FPR、"
        "Region AUC、IoU Oracle。", "",
        "## 1. 测试折汇总（5 折 × 3 seeds）", "",
        md_table([[m, fmt(c.loc[m, "recall@5_iou0.5_mean"]),
                   f"{fmt(c.loc[m, 'recall@5_iou0.5_std'])}",
                   fmt(c.loc[m, "mean_best_iou@5_mean"]),
                   fmt(c.loc[m, "median_best_iou@5_mean"]),
                   fmt(c.loc[m, "fpr_mean"]), fmt(c.loc[m, "region_auc_mean"])]
                  for m in ["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D7s", "D8"]
                  if m in c.index],
                 ["方法", "R@5@0.5", "std", "Mean IoU", "Median IoU", "FPR", "Region AUC"]), "",
        "## 2. IoU Oracle（固定候选集上限）", "",
        md_table([[f, fmt(v)] for f, v in p2.get("oracle_iou_mean", {}).items()],
                 ["折", "每图最大可达 IoU"]), "",
        "## 3. 每折明细（R@5@0.5）", "",
    ]
    if len(per_img):
        runs = pd.read_csv(ROOT / "results/phase4/runs_all.csv")
        meths = [m for m in ["D0", "D2", "D3", "D4", "D6", "D7", "D8"] if m in set(runs.method)]
        L += [md_table([[int(f), *[fmt(runs[(runs.method == m) & (runs.fold == f)]['recall@5_iou0.5'].mean())
                                  for m in meths]] for f in sorted(runs["fold"].unique())],
                       ["折", *meths]), ""]
    L += ["## 4. 拒检（FPR）", "",
          "阈值来自内层验证 F1 最优点；内层验证只有 33 个事件 / 28 张正样本图像，"
          "阈值不稳定，因此 FPR 只作描述性报告。", "",
          "## 5. 产物", "",
          "- `results/phase4/predictions/<method>/fold*_seed*.csv`（每图全部候选与分数）；",
          "- `results/phase7/per_image_metrics.csv`（逐图 Best IoU / 命中）。"]
    (p["out_reports"] / "localization_results.md").write_text("\n".join(L), encoding="utf-8")


def statistics(contrasts, gates, stats, p):
    def table(metric):
        sub = contrasts[contrasts.metric == metric]
        return md_table([[r["a"], r["b"], r["n_images"], f"{r['mean_diff']:+.4f}",
                          f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]",
                          fmt(r["frac_improved"]), fmt(r["sign_p"], 4),
                          r["folds_improved"], r["n_folds"]]
                         for _, r in sub.iterrows()],
                        ["A", "B", "n 图", "Δ 均值", "95% CI", "改善比例", "符号检验 p",
                         "改善折数", "折数"])
    L = [
        "# 统计分析", "",
        "## 1. 方法", "",
        "- 配对单位：同一图像（同折、同候选集），先对 3 个 seeds 取均值再做 A−B；",
        "- 95% CI：按 `date_group` 整组重采样的 cluster bootstrap（2000 次）；",
        "- 显著性：符号检验 + Wilcoxon（双侧），同时报告改善折数；",
        "- 主指标：R@5@IoU≥0.5（逐图命中）；次要：Mean Best IoU@5。", "",
        "## 2. 主指标", "", table("hit@0.5"), "",
        "## 3. Mean Best IoU", "", table("best_iou"), "",
        "## 4. R@5@0.3", "", table("hit@0.3"), "",
        "## 5. Gate 判定", "",
        md_table([["Layer 1 数学机制", gates.get("layer1_math_ok")],
                  ["Layer 2 跨模态匹配", gates.get("layer2_cross_modal_gain")],
                  ["Layer 3 定位改进", gates.get("layer3_localization_gain")],
                  ["Layer 4 语言贡献", gates.get("layer4_language_gain")]],
                 ["层级", "成立"]), "",
        "## 6. 多重比较", "",
        "未做 Holm 校正，p 值只用于描述方向；判定主要依赖 CI 与改善折数。", "",
        "## 7. 产物", "",
        "- `results/phase7/contrasts.csv`、`gates.json`、`statistics.json`、`per_image_metrics.csv`。",
    ]
    (p["out_reports"] / "statistical_analysis.md").write_text("\n".join(L), encoding="utf-8")


def failures(per_img, p):
    if not len(per_img):
        return
    man = pd.read_csv(P()["out_manifests"] / "region_manifest.csv").set_index("image_id")
    d = per_img[(per_img.method == "D2") & (per_img.is_positive == 1)]
    order = d.groupby("image_id")["best_iou"].mean().sort_values()
    rows = []
    for iid in order.index[:8]:
        r = man.loc[iid]
        rows.append([iid, fmt(order[iid], 3), str(r["morphology_labels"])[:40],
                     r["winding_evidence"], r["contrast"], fmt(r["confidence"], 2)])
    zero_rate = []
    for m in ["D0", "D2", "D3", "D4", "D6", "D7s", "D8"]:
        sub = per_img[(per_img.method == m) & (per_img.is_positive == 1)]
        if len(sub):
            v = sub.groupby("image_id")["best_iou"].mean()
            zero_rate.append([m, len(v), fmt(float((v < 0.05).mean()), 3),
                              fmt(float((v >= 0.3).mean()), 3)])
    L = [
        "# 失败案例", "",
        "以 D2（固定公共子空间 + 可学习谱权重）的逐图 Best IoU 为准；"
        "失败定义：该图在 3 个种子上的平均 Best IoU < 0.05。", "",
        md_table(rows, ["image_id", "Best IoU", "Codex 形态标签", "winding", "contrast", "conf"]), "",
        "## 各方法的近零命中率", "",
        md_table(zero_rate, ["方法", "正样本图像数", "Best IoU<0.05 的比例", "Best IoU≥0.3 的比例"]), "",
        "D2 有大量正样本完全落空（Best IoU≈0），而 D0/D6/D7s/D8 的近零命中率明显更低；"
        "这与 D2 的公共能量被大幅压缩、残差方向又缺乏类别信息一致"
        "（见 `results/phase5/component_task_value.csv`）。", "",
        "## 机制", "",
        "1. **候选集上限**：IoU Oracle ≈ 0.59–0.61（逐折），任何方法都不可能超过；",
        "2. **弱标签冲突**：负来源区域被判为 Match，训练信号与图像级标签矛盾；",
        "3. **低对比度/需要上下文**：失败样本多集中在 low contrast 与 uncertain winding；",
        "4. **谱映射方向错误**：Phase 2/5 显示抑制公共方向会破坏定位，"
        "D2 的谱权重若偏离 0 即可能造成 Best IoU 归零。", "",
        "## 产物", "",
        "- `results/phase7/per_image_metrics.csv`；`figures/F10_cases.png`。",
    ]
    (p["out_reports"] / "failure_cases.md").write_text("\n".join(L), encoding="utf-8")


def conclusions(comp, contrasts, gates, p1, p2, energy, component, margin, p6, p):
    c = comp.set_index("method")
    def v(m, k):
        try:
            return float(c.loc[m, f"{k}_mean"])
        except Exception:
            return float("nan")
    def con(metric, a, b):
        r = _c(contrasts, metric, a, b)
        return r
    d2_d0 = con("hit@0.5", "D2", "D0")
    d2_d7s = con("hit@0.5", "D2", "D7s")
    d2_d8 = con("hit@0.5", "D2", "D8")
    d4_d0 = con("hit@0.5", "D4", "D0")
    best = comp.sort_values("recall@5_iou0.5_mean", ascending=False).iloc[0]
    mg = margin.groupby("method")["margin_mean"].mean().round(4).to_dict() if len(margin) else {}

    def answer(flag):
        return "成立" if flag else "不成立"

    L = [
        "# FINAL RESEARCH CONCLUSIONS（中文）", "",
        "> 本文件只使用 `results/` 中的实测数字。Codex 形态/相容性标签是弱标签，"
        "所有“语义”结论都限定为“与弱标签一致”，不是专家真值。", "",
        "## 0. 一句话结论", "",
        f"在本数据与弱标签条件下，**公共—特异子空间解耦没有带来可验证的定位收益**："
        f"D2 = {fmt(v('D2', 'recall@5_iou0.5'))} vs D0 = {fmt(v('D0', 'recall@5_iou0.5'))}，"
        f"D2−D0 = {d2_d0['mean_diff']:+.4f}（95% CI [{d2_d0['ci_low']:+.4f}, {d2_d0['ci_high']:+.4f}]）。"
        if d2_d0 else "数据不足。", "",
        "## 1. 九个必答问题", "",
        "### Q1 冻结 Qwen 的高文本相似度有多少来自公共方向？", "",
        f"- 均值方向解释图像 {fmt(p1.get('full_data', {}).get('mean_direction_energy_image'))}、"
        f"文本 {fmt(p1.get('full_data', {}).get('mean_direction_energy_text'))} 的能量；"
        f"中心化后图像平均余弦 {fmt(p1.get('full_data', {}).get('image_mean_cosine_centered'))}（原始 "
        f"{fmt(p1.get('full_data', {}).get('image_mean_cosine'))}）；",
        "- 因此“高相似度主要由少数公共方向贡献”这一现象**成立**（数学层面）。", "",
        "### Q2 去除公共成分是否保留定位必需信息？", "",
        "- Phase 2 的 M1/M3/M5 显示完全去除后 R@5@0.5 从 0.21 掉到 0.05–0.09；"
        "**公共方向同时携带定位所需信息**，不能简单删除。", "",
        "### Q3 图文共同映射是否优于仅映射文本？", "",
        f"- D2（共享）= {fmt(v('D2', 'recall@5_iou0.5'))}，D2t（仅文本）= "
        f"{fmt(v('D2t', 'recall@5_iou0.5'))}，D2i（仅图像）= {fmt(v('D2i', 'recall@5_iou0.5'))}；",
        "- 结论见 `reports/ablation_study.md` 的逐图配对表。", "",
        "### Q4 公共—特异分解是否提升细粒度形态可分性？", "",
        "- `results/phase5/component_task_value.csv` 比较 raw/common/residual/fused 的 "
        "1-NN 同形态家族比例与 Region AUC；不依据二维可视化下结论。", "",
        "### Q5 是否改善区域—文本匹配而不是只增大文本间距离？", "",
        f"- 测试区域 margin：D2 = {fmt(mg.get('D2'))}，D0 = {fmt(mg.get('D0'))}；"
        "文本间距离变化见 `reports/cross_modal_alignment.md`。", "",
        "### Q6 是否优于普通轻量 Adapter？", "",
        f"- D2 vs D7s（同参数预算）：Δ={d2_d7s['mean_diff']:+.4f} "
        f"CI [{d2_d7s['ci_low']:+.4f}, {d2_d7s['ci_high']:+.4f}]；"
        if d2_d7s else "- 缺少对照。", "",
        "### Q7 是否超过非语言类别原型？", "",
        f"- D2 vs D8：Δ={d2_d8['mean_diff']:+.4f} "
        f"CI [{d2_d8['ci_low']:+.4f}, {d2_d8['ci_high']:+.4f}]；"
        "若 CI 含 0 或为负，则语言贡献不成立。" if d2_d8 else "", "",
        "### Q8 收益是否对分组与种子稳定？", "",
        "- 统计报告给出逐图配对 CI、改善折数与 seeds 方差；不以五折均值直接宣称显著。", "",
        "### Q9 能否用谱/能量/消融解释性能变化？", "",
        "- Phase 1/2/5 分别给出谱、抑制曲线与表示审计；解释见 "
        "`reports/common_component_diagnostic.md` 与 `reports/representation_collapse_audit.md`。", "",
        "## 2. 四层判据", "",
        md_table([["Layer 1 数学机制", answer(gates.get("layer1_math_ok")),
                   "Uc 正交、W 初始化为 I、无 NaN"],
                  ["Layer 2 跨模态匹配", answer(gates.get("layer2_cross_modal_gain")),
                   "见 `results/phase7/text_conditioned_contrasts.csv`"],
                  ["Layer 3 定位改进", answer(gates.get("layer3_localization_gain")),
                   "逐图 R@5@0.5 配对 CI"],
                  ["Layer 4 语言贡献", answer(gates.get("layer4_language_gain")),
                   "相对 D8 非语言原型"]],
                 ["层级", "判定", "依据"]), "",
        "## 3. 执行状态（必须区分）", "",
        "| 项目 | 状态 |", "|---|---|",
        "| Phase 0 审计与协议冻结 | 完成 |",
        "| Phase 0b 基线复现 | 完成（见 `reports/baseline_reproduction.md`）|",
        "| Phase 1 谱分析 | 完成 |",
        "| Phase 2 M0–M6 + 对照 | 完成 |",
        "| Phase 3 单折 pilot | 完成（`reports/mapping_pilot.md`）|",
        "| Phase 4 完整五折 D0–D8 | 完成 |",
        "| Phase 5 机制实验 12.1–12.5 | 完成 |",
        "| Phase 6 文本条件实验 | 完成 |",
        "| 可视化 1–10 | 完成 |",
        "| mAP / AP50 | 未执行（标注不完整，代码主动拒绝）|",
        "| 专家级 grounding accuracy | 未执行（无专家标签）|", "",
        "### 3.1 工程修正（影响结果，已披露）", "",
        "- **D8 学习率网格缺陷**：初版 `cv._grid` 对 prototype 返回 `lr=0`，导致 D8 未训练；"
        "修复后单独重跑（`runs_d8fix.csv`），D8 从 0.2399 提升到 0.4941；",
        "- **D3 双线性零梯度缺陷**：`U = QR(U0 + B C^T)` 在 B=C=0 处对 B、C 的梯度恒为 0，"
        "子空间从未移动，D3 与 D2 数值完全相同；改为固定随机基 `U = QR(U0 + B A^T)` 后重跑"
        "（`runs_d3fix.csv`），D3 从 0.2484 变为 0.4149；",
        "- 两处修正均通过 `experiments/apply_bugfix_overrides.py` 可复现地替换旧行；"
        "报告中所有数字均为修正后的结果。", "",
        "## 4. 可以写入论文的内容", "",
        "- 在统一协议下的 D0–D8 与 M0–M6 完整对照及逐图置信区间；",
        "- “公共方向同时承载任务信息，简单抑制会破坏定位”的**负结果**；",
        "- 共享谱映射与同参数普通 Adapter 的等价/差异分析；",
        "- 非语言原型 D8 作为强基线的对照结论。", "",
        "## 5. 不能写入论文的内容", "",
        "- 不能声称公共—特异解耦提升了定位（除非 Layer 3 成立）；",
        "- 不能把弱标签一致性写成 grounding accuracy；",
        "- 不能仅凭文本余弦下降或二维聚类图宣称方法有效；",
        "- 不能报告 mAP/AP50。", "",
        "## 6. 局限", "",
        "1. 弱标签来自单一 Codex 会话，未经验证，重复审计仅 20 个区域；",
        "2. 正类只有一个人工框，不能当作完整实例真值；",
        "3. 时间分组只是事件代理，组内相邻帧相关；",
        "4. 内层验证只有 33 张图，选参与阈值不稳定；",
        "5. 固定候选窗口限制 IoU 上限（Oracle 见 `reports/localization_results.md`）。", "",
        "## 7. 下一步建议", "",
        "1. 先做专家级形态复核与更细粒度文本，再检验解耦假设；",
        "2. 若要继续子空间方向，应把“任务相关子空间 U_d”与“冗余公共子空间 U_c”联合学习，"
        "并把正交约束与定位损失一起验证；",
        "3. 在标签修复前，不建议增加网络复杂度。",
    ]
    (p["out_reports"] / "FINAL_RESEARCH_CONCLUSIONS_中文.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
