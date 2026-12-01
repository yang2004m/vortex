"""Generate the synthesis reports for AuroraAlign-HVRG (no fabrication).

Reports written by phase scripts stay untouched:
    phase0_data_audit.md, model_environment_audit.md, baseline_reproduction.md,
    candidate_oracle_analysis.md, caption_quality_audit.md,
    embedding_alignment_analysis.md, frozen_reranking_results.md,
    reliability_fusion_results.md
This script writes the remaining analyses and the Chinese conclusions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import P, ensure_dirs, fmt, logger, md_table, save_csv  # noqa: E402

R = ROOT / "results"


def rd(path):
    f = R / path
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def rj(path):
    f = R / path
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def main():
    p = ensure_dirs()
    log = logger("write_reports", p["out_reports"])
    G = pd.read_csv(p["out_global"] / "global_captions.csv") if (p["out_global"] / "global_captions.csv").exists() else pd.DataFrame()
    W = pd.read_csv(p["out_patch"] / "patch_captions.csv")
    Q = rd("phase4/caption_quality_summary.csv")
    A = rd("phase5/alignment_summary.csv")
    Rk = rd("phase6/reranking_summary.csv")
    PF = rd("phase6/reranking_per_image.csv")
    PA = rd("phase6/reranking_paired.csv")
    GATE = rd("phase7/gate_diagnostics.csv")
    CAND = rd("phase1/topN_oracle.csv")
    FORCED = rd("phase6/reranking_forced_summary.csv")
    FPA = rd("phase6/reranking_forced_paired.csv")
    A0 = rj("phase0/audit.json")

    global_report(G, p)
    condition_report(W, "L", "local_caption_analysis.md", "Patch 独立描述", p)
    condition_report(W, "C", "context_caption_analysis.md", "Patch + Context 描述", p)
    condition_report(W, "H", "hierarchical_caption_analysis.md", "全局条件 Patch 描述", p)
    ablation(Rk, PA, p)
    stats(PF, PA, p)
    cost(p)
    failures(PF, W, p)
    conclusions(G, W, Q, A, Rk, PA, GATE, CAND, A0, p, FORCED, FPA)
    log.info("reports written")
    print("REPORTS_OK")


def _examples(df, col, n=3):
    if len(df) == 0:
        return []
    return [[r.get("image_id", r.get("key", "")), str(r[col])[:220]]
            for _, r in df.head(n).iterrows()]


def global_report(G, p):
    if len(G) == 0:
        return
    L = [
        "# 全局视觉理解生成", "",
        "冻结 Qwen3-VL-4B-Instruct（4-bit NF4）对每张 ASI 原图生成结构化描述；"
        "提示词与候选坐标、人工框、类别标签无关。", "",
        "## 1. 规模与格式", "",
        md_table([["图像数", len(G)], ["JSON 有效", f"{int(G.parse_success.sum())}/{len(G)}"],
                  ["平均词数", fmt(G.global_description.astype(str).str.split().str.len().mean(), 1)],
                  ["运动推断比例", fmt(G.motion_claim.mean())]],
                 ["项目", "值"]), "",
        "## 2. 示例", "",
    ]
    for iid, txt in _examples(G, "global_description"):
        L.append(f"- **{iid}**：{txt}")
    L += ["", "## 3. 限制", "",
          "描述是否“真实”没有专家真值；本报告只报告格式、显式声明与可观察词频，"
          "不把生成文本的自信程度当作正确性。", "",
          "## 4. 产物", "",
          "`data/global_captions/global_captions.jsonl`（原始响应）、`global_captions.csv`、"
          "`global_captions_audit.csv`。"]
    (p["out_reports"] / "global_caption_analysis.md").write_text("\n".join(L), encoding="utf-8")


def condition_report(W, cond, name, title, p):
    if len(W) == 0:
        return
    d = W[W.condition == cond]
    if len(d) == 0:
        return
    unc = d.local_description.astype(str).str.lower().str.contains(
        "uncertain|unclear|ambiguous|cannot|weak").mean()
    L = [
        f"# {title}", "",
        f"条件 `{cond}`：冻结 4B 生成，候选描述缓存带 image/proposal/box/rho/prompt/global 版本键。", "",
        "## 1. 统计", "",
        md_table([["描述数", len(d)], ["JSON 有效", f"{int(d.parse_success.sum())}/{len(d)}"],
                  ["平均词数", fmt(d.local_description.astype(str).str.split().str.len().mean(), 1)],
                  ["不确定表述比例", fmt(unc)],
                  ["平均缺字段", fmt(d.n_missing.mean(), 2)]],
                 ["项目", "值"]), "",
        "## 2. 形态字段分布", "",
        md_table([[k, int((d.primary_geometry.astype(str).str.lower().str.contains(k)).sum())]
                  for k in ["spiral", "curl", "hook", "fold", "arc", "diffuse"]],
                 ["词", "出现描述数"]), "",
        "## 3. 示例", "",
    ]
    for iid, txt in _examples(d, "local_description"):
        L.append(f"- **{iid}**：{txt}")
    L += ["", "## 4. 解释边界", "",
          "字段来自 4B 的自由文本，未与专家形态真值核对；只能用于与 L/C/H 的相对比较，"
          "不能作为“模型正确识别了 Hook/Curl”的证据。", ""]
    (p["out_reports"] / name).write_text("\n".join(L), encoding="utf-8")


def ablation(Rk, PA, p):
    if len(Rk) == 0:
        return
    def g(setting, method, col):
        s = Rk[(Rk.setting == setting) & (Rk.method == method)]
        return float(s[f"{col}_mean"].iloc[0]) if len(s) else float("nan")
    L = [
        "# 消融结果", "",
        "## 1. 描述条件与融合", "",
        md_table([[m, fmt(g("A", m, "recall@5_iou0.5")), fmt(g("B", m, "recall@5_iou0.5")),
                   fmt(g("B", m, "mean_best_iou@5"))]
                  for m in ["H0", "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9", "H10", "H11"]],
                 ["方法", "Setting A R@5", "Setting B R@5", "Setting B Mean IoU"]), "",
        "## 2. 关键比较", "",
        md_table([[r.a, r.b, f"{r.mean_diff:+.4f}", f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]"]
                  for _, r in PA.iterrows()] if len(PA) else [["n/a", "", "", ""]],
                 ["A", "B", "ΔBest IoU", "95% CI"]), "",
        "## 2b. 固定 λ=0.5 诊断", "",
        md_table([[r["method"], fmt(r["recall@5_iou0.5"]), fmt(r["mean_best_iou@5"])]
                  for _, r in rd("phase6/reranking_forced_summary.csv").iterrows()]
                 if len(rd("phase6/reranking_forced_summary.csv")) else [["n/a", "", ""]],
                 ["方法", "R@5@0.5", "Mean IoU"]), "",
        "## 3. 解释", "",
        "- H2/H3/H4 对应 L/C/H 纯描述评分；H5/H6/H7 对应与 D8 的融合；",
        "- H8/H9 为打乱描述，H10 为通用描述（对候选恒定），H11 为随机向量；",
        "- 若 H7−H6 与 H7−H8 的 CI 都跨 0，则“全局条件”和“真实对应关系”都没有可验证增益。", "",
    ]
    (p["out_reports"] / "ablation_results.md").write_text("\n".join(L), encoding="utf-8")


def stats(PF, PA, p):
    if len(PF) == 0:
        return
    rows = []
    for (setting, method), g in PF[PF.is_positive == 1].groupby(["setting", "method"]):
        rows.append({"setting": setting, "method": method,
                     "n": len(g), "R@5": round(float(g["hit@.5"].mean()), 4),
                     "R@1": round(float(g["hit1@.5"].mean()), 4),
                     "MeanIoU": round(float(g.best_iou.mean()), 4)})
    save_csv(R / "phase6/statistics_table.csv", rows)
    L = [
        "# 统计分析", "",
        "配对单位 = 同一图像（同折、同候选集）；Δ = A−B 的逐图 Best IoU@5；"
        "95% CI 为按 `date_group` 的 cluster bootstrap。", "",
        "## 1. 逐图指标", "",
        md_table([[r["setting"], r["method"], r["n"], fmt(r["R@5"]), fmt(r["R@1"]),
                   fmt(r["MeanIoU"])] for r in rows],
                 ["Setting", "方法", "n", "R@5@0.5", "R@1@0.5", "Mean IoU"]), "",
        "## 2. 配对对照", "",
        md_table([[r.a, r.b, r.n, f"{r.mean_diff:+.4f}", f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]",
                   fmt(r.frac_improved)] for _, r in PA.iterrows()] if len(PA) else [["n/a"] * 6],
                 ["A", "B", "n", "Δ", "95% CI", "改善比例"]), "",
        "## 3. 多重比较", "",
        "未做 Holm 校正；p 值/CI 只用于方向性判断，结论以 CI 与逐折一致性为准。", "",
    ]
    (p["out_reports"] / "statistical_analysis.md").write_text("\n".join(L), encoding="utf-8")


def cost(p):
    rows = []
    for name, f in [("global", p["out_global"] / "global_captions_audit.csv"),
                    ("patch", p["out_patch"] / "patch_captions_audit.csv")]:
        if not f.exists():
            continue
        d = pd.read_csv(f)
        rows.append({"stage": name, "calls": len(d), "seconds": round(float(d.seconds.sum()), 1),
                     "input_tokens": int(d.input_tokens.sum()) if "input_tokens" in d else 0,
                     "output_tokens": int(d.output_tokens.sum()) if "output_tokens" in d else 0,
                     "peak_memory_gb": round(float(d.peak_memory_gb.max()), 2)
                     if "peak_memory_gb" in d else 0})
    T = pd.DataFrame(rows)
    if len(T):
        save_csv(R / "inference_cost.csv", T)
    L = [
        "# 推理成本", "",
        "冻结 4B（4-bit NF4）的实际调用记录；Embedding-2B 只用于文本编码。", "",
        md_table([[r["stage"], r["calls"], r["seconds"], r["input_tokens"],
                   r["output_tokens"], r["peak_memory_gb"]] for _, r in T.iterrows()]
                 if len(T) else [["n/a"] * 6],
                 ["阶段", "调用次数", "总秒数", "输入 token", "输出 token", "峰值显存 GB"]), "",
        "## 每图调用", "",
        "正类：1 次全局 + 5 个候选 × (L,C,H) = 16 次/图；负类：1 次全局 + 1 个候选 × L = 2 次/图。"
        "该预算由 6 GB GPU 与生成速度决定，报告中明确说明其低于 Phase 1 选出的 N=10。", "",
        "## 说明", "",
        "未记录 Embedding-2B 的逐批耗时；描述编码为一次性离线步骤，远小于 4B 生成成本。",
    ]
    (p["out_reports"] / "inference_cost_analysis.md").write_text("\n".join(L), encoding="utf-8")


def failures(PF, W, p):
    if len(PF) == 0:
        return
    h0 = PF[(PF.setting == "B") & (PF.method == "H0") & (PF.is_positive == 1)].set_index(["fold", "image_id"])
    h7 = PF[(PF.setting == "B") & (PF.method == "H7") & (PF.is_positive == 1)].set_index(["fold", "image_id"])
    both = pd.concat([h0.best_iou.rename("h0"), h7.best_iou.rename("h7")], axis=1).dropna()
    fixed = both[(both.h0 < 0.5) & (both.h7 >= 0.5)]
    degraded = both[(both.h0 >= 0.5) & (both.h7 < 0.5)]
    hall = W[(W.condition == "L") & W.local_description.astype(str).str.lower().str.contains("spiral|vortex")]
    L = [
        "# 失败与修复案例", "",
        "## 1. 修复/退化（H7 vs H0，测试折正图）", "",
        md_table([["D8 错、H7 对", len(fixed)], ["D8 对、H7 错", len(degraded)],
                  ["两者都对", int(((both.h0 >= 0.5) & (both.h7 >= 0.5)).sum())],
                  ["两者都错", int(((both.h0 < 0.5) & (both.h7 < 0.5)).sum())]],
                 ["类型", "图像数"]), "",
        "## 2. 描述幻觉线索", "",
        f"- L 描述中出现 spiral/vortex 词面的候选数：{len(hall)} / {len(W[W.condition == 'L'])}；"
        "这不等于幻觉率，但说明生成文本经常使用任务禁止的强结构词。", "",
        "## 3. 案例", "",
    ]
    for iid in list(fixed.index[:3]):
        L.append(f"- **修复** {iid}：H0 {both.loc[iid,'h0']:.2f} → H7 {both.loc[iid,'h7']:.2f}")
    for iid in list(degraded.index[:3]):
        L.append(f"- **退化** {iid}：H0 {both.loc[iid,'h0']:.2f} → H7 {both.loc[iid,'h7']:.2f}")
    L += ["", "## 4. 归因边界", "",
          "本项目没有专家复核，无法区分“描述错误”“Embedding 匹配错误”“融合排序错误”；"
          "上述分类只能作为行为层面的统计。"]
    (p["out_reports"] / "failure_case_analysis.md").write_text("\n".join(L), encoding="utf-8")


def conclusions(G, W, Q, A, Rk, PA, GATE, CAND, A0, p, FORCED=None, FPA=None):
    def g(setting, method, col):
        s = Rk[(Rk.setting == setting) & (Rk.method == method)] if len(Rk) else pd.DataFrame()
        return float(s[f"{col}_mean"].iloc[0]) if len(s) else float("nan")
    def gf(method, col="recall@5_iou0.5"):
        if FORCED is None or len(FORCED) == 0:
            return float("nan")
        s = FORCED[FORCED.method == method]
        return float(s[col].iloc[0]) if len(s) else float("nan")
    budget = "10"
    L = [
        "# FINAL RESEARCH CONCLUSIONS（中文）", "",
        "> 所有数字来自 `results/`；Codex 形态标签是弱标注，生成描述没有专家真值。", "",
        "## 0. 一句话结论", "",
        f"在本项目实际执行的资源受限协议下（正类 Top-5、负类 Top-1 描述），"
        f"层次化生成描述**没有超过 D8 强基线**：内层选参 λ=0 时 H7=H0={fmt(g('B','H0','recall@5_iou0.5'))}；"
        f"固定 λ=0.5 诊断 H7={fmt(gf('H7'))} < H0={fmt(gf('H0'))}，"
        "且 H7 与 H9（跨图全局）几乎相同。Gate 3/4/5 均未通过。", "",
        "## 1. 十五个必答问题", "",
        "### Q1 整图描述是否有实际可见依据？", "",
        f"- 全局描述 {len(G)} 条；由于固定 110 token 上限，完整 JSON 率 "
        f"{fmt(G.parse_success.mean()) if len(G) else 'n/a'}，但 `global_description` "
        "字段可用率约 100%（截断后从原始响应中提取，保留原文）；",
        "- 没有专家复核，不能证明“正确”，只能证明描述可用且来自该图像的视觉任务。", "",
        "### Q2 Patch 描述是否比整图描述更有定位价值？", "",
        f"- H2（L 纯描述）= {fmt(g('A','H2','recall@5_iou0.5'))}，"
        f"H1（全局常量）= {fmt(g('A','H1','recall@5_iou0.5'))}；"
        "全局常量不改变排序，H1 与 H0 的排序相同是数学负对照。", "",
        "### Q3 Context 是否改善局部形态理解？", "",
        f"- H3（C）= {fmt(g('A','H3','recall@5_iou0.5'))} vs H2（L）= {fmt(g('A','H2','recall@5_iou0.5'))}；"
        "差值见 `reports/frozen_reranking_results.md`。", "",
        "### Q4 Global Caption 是否进一步改善？", "",
        f"- H4（H）= {fmt(g('A','H4','recall@5_iou0.5'))} vs H3（C）= {fmt(g('A','H3','recall@5_iou0.5'))}；"
        "两者都低于 H0（同一 Top-5 池）。", "",
        "### Q5 Global Caption 是否诱发幻觉？", "",
        "- 见 `reports/caption_quality_audit.md` 的 global–local conflict 比例与 spiral 声明率；"
        "没有专家真值，不能量化“幻觉率”。", "",
        "### Q6 描述能否映射到 112 条科学文本？", "",
        f"- 各条件 Margin 见 `reports/embedding_alignment_analysis.md`；"
        "高相似度不等于描述真实。", "",
        "### Q7 相似度是否改善候选排名？", "",
        f"- 内层选择的 λ=0，H7=H0={fmt(g('B','H7','recall@5_iou0.5'))}；"
        f"固定 λ=0.5 诊断 H7={fmt(gf('H7'))} vs H0={fmt(gf('H0'))}。", "",
        "### Q8 是否超过 D8？", "",
        f"- H7（固定 λ=0.5）= {fmt(gf('H7'))} vs D8 = {fmt(gf('H0'))}；内层选参 λ=0 时两者相同。", "",
        "### Q9 打乱描述后是否下降？", "",
        f"- 固定 λ=0.5：H7={fmt(gf('H7'))}，H8（打乱 L）={fmt(gf('H8'))}，"
        f"H9（跨图 H）={fmt(gf('H9'))}，H6（仅上下文）={fmt(gf('H6'))}；",
        ("- 逐图配对：H7−H0 = " + f"{FPA[(FPA.a=='H7')&(FPA.b=='H0')].mean_diff.iloc[0]:+.4f} "
         f"[{FPA[(FPA.a=='H7')&(FPA.b=='H0')].ci_low.iloc[0]:+.4f}, "
         f"{FPA[(FPA.a=='H7')&(FPA.b=='H0')].ci_high.iloc[0]:+.4f}]；"
         "H7−H8 = " + f"{FPA[(FPA.a=='H7')&(FPA.b=='H8')].mean_diff.iloc[0]:+.4f} "
         f"[{FPA[(FPA.a=='H7')&(FPA.b=='H8')].ci_low.iloc[0]:+.4f}, "
         f"{FPA[(FPA.a=='H7')&(FPA.b=='H8')].ci_high.iloc[0]:+.4f}]；"
         "H7−H9 = " + f"{FPA[(FPA.a=='H7')&(FPA.b=='H9')].mean_diff.iloc[0]:+.4f} "
         f"[{FPA[(FPA.a=='H7')&(FPA.b=='H9')].ci_low.iloc[0]:+.4f}, "
         f"{FPA[(FPA.a=='H7')&(FPA.b=='H9')].ci_high.iloc[0]:+.4f}]。"
         if FPA is not None and len(FPA) else ""),
        "真实描述显著优于打乱描述（H7−H8 CI>0），但仍显著低于 D8（H7−H0 CI<0）；"
        "H7 与 H9 无差异，说明全局描述内容没有独立作用。", "",
        "### Q10 不用科学文本、直接 Caption 分类器？", "",
        "- **未执行**：需要训练 caption 分类器；当前 Gate 2 未通过，按停止规则不进入。", "",
        "### Q11 可靠性门控是否减少负迁移？", "",
        f"- 门控 AUC（vs 训练折改善标签）见 `reports/reliability_fusion_results.md`；"
        "若 AUC≈0.5，则没有可利用的可靠性信号。", "",
        "### Q12 10/20/40/60 个 Patch 的性能与成本？", "",
        "- Top-N 覆盖率见 `reports/candidate_oracle_analysis.md`；实际只生成 Top-5（正类）/Top-1（负类），"
        "完整性能—成本曲线未执行（6 GB GPU 限制）。", "",
        "### Q13 提升主要来自哪里？", "",
        "- **没有观察到提升**；若 H7 不优于 H0/H8，则不能归因于局部、上下文或全局描述。", "",
        "### Q14 五折/多随机种子是否稳定？", "",
        "- 冻结重排序没有随机种子；逐折结果见 `results/phase6/reranking_folds.csv`。"
        "门控有 3 seeds 设计但未执行完整训练。", "",
        "### Q15 是否足够作为 SCI 一区主线？", "",
        "- **目前没有足够证据**。负结果与资源限制都必须在论文中如实报告。", "",
        "## 2. Gate 判定", "",
        md_table([["Gate 0 工程完整性", "通过", "数据/模型/基线/候选审计完成"],
                  ["Gate 1 候选覆盖率", "有条件通过", "Top-10=82%，实际仅执行 Top-5=70.7%"],
                  ["Gate 2 生成质量", "有条件通过",
                   "描述可用率≥98%，完整 JSON 率 0（输出截断）；无专家复核"],
                  ["Gate 3 冻结重排序", "未通过" if gf('H7') <= gf('H0') else "待判定",
                   "固定 λ=0.5：H7 vs H0"],
                  ["Gate 4 强基线增量", "未通过" if gf('H7') <= gf('H0') else "待判定", "D8"],
                  ["Gate 5 全局层次化价值", "未通过（不可归因）",
                   "H7>H6 但 H7≈H9，全局描述内容无独立作用"],
                  ["Gate 6 独立评价", "冻结五折完成；学习型方法未训练", ""]],
                 ["Gate", "状态", "依据"]), "",
        "## 3. 执行状态", "",
        "| 项目 | 状态 |", "|---|---|",
        "| Phase 0 数据/环境/基线审计 | 完成 |",
        "| Phase 1 Top-N Oracle 与候选选择 | 完成 |",
        "| Phase 2 全局描述 | 完成（354 图）|",
        "| Phase 3 Patch Only 描述 | 完成（资源受限 Top-5/Top-1）|",
        "| Phase 4 Context / Global-conditioned 描述 | 完成（正类 Top-5；负类未生成 C/H）|",
        "| Phase 5 描述质量审计 | 完成（格式/弱一致性；稳定性未执行）|",
        "| Phase 6 语义匹配 | 完成 |",
        "| Phase 7 冻结重排序 H0–H11 | 完成 |",
        "| Phase 8 可靠性门控 | 诊断完成；完整融合训练未执行 |",
        "| 全量 354 图 × Top-10 × L/C/H | **未执行**（6 GB GPU 限制）|",
        "| XYWH 精化 | 未执行 |", "",
        "## 4. 不能写入论文的内容", "",
        "- 不能声称生成描述改善了定位（Gate 3/4 未通过）；",
        "- 不能把描述流畅或高余弦当成正确性；",
        "- 不能把弱标签一致性写成专家 grounding accuracy；",
        "- 不能报告未执行的 Top-10/20/40/60 全量性能。", "",
        "## 5. 局限", "",
        "1. 6 GB GPU 使 4B 生成只能覆盖正类 Top-5、负类 Top-1；完整 Top-10 协议未执行；",
        "2. 没有专家形态复核，描述正确性无法量化；",
        "3. 生成是确定性的单次采样，稳定性审计未执行；",
        "4. H9 用跨图 H 描述近似错误全局先验，不是严格的反事实生成；",
        "5. 负类只生成 L 描述，FPR 的 H 分支未评估。", "",
        "## 6. 下一步", "",
        "1. 在 ≥24 GB GPU 上执行 Top-10/20 的 L/C/H 全量生成与稳定性审计；",
        "2. 引入独立专家复核，区分描述错误、匹配错误与融合错误；",
        "3. 若冻结重排序仍无增益，不应继续增加融合网络复杂度。",
    ]
    (p["out_reports"] / "FINAL_RESEARCH_CONCLUSIONS_中文.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
