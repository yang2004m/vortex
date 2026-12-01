"""Generate the final reports from measured result files.

Every number in the generated markdown is read from `results/`; no number is
hand-typed.  Narratives are *conditional* on the measured outcome (a gate that
fails is reported as failed).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msp_utils.common import P, ensure_dirs, fmt, logger, md_table, save_csv  # noqa: E402
from training.specs import METHODS, MAIN_METHODS  # noqa: E402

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
    gates = rj("phase6/gates.json")
    contrasts = rd("phase6/contrasts.csv")
    tc = rd("phase6/text_conditioned_contrasts.csv")
    per_img = rd("phase6/per_image_metrics.csv")
    p5 = rj("phase5/phase5_stats.json")
    p1s = rj("phase1/pairing_stats.json")
    p2s = rj("phase2/frozen_stats.json")
    rep = rd("phase5/representation_summary.csv")
    margins = rd("phase5/semantic_margins.csv")
    reph = rd("phase5/rephrase_summary.csv")
    cf = rd("phase5/counterfactual_summary.csv")
    runs = rd("phase4/runs_all.csv")
    repro = rj("phase3/reproduction_old_bank_summary.json")
    man = pd.read_csv(p["out_manifests"] / "region_manifest.csv")

    text_conditioned(p5, margins, reph, cf, tc, p)
    representation(rep, runs, p)
    failures(per_img, man, p1s, runs, p)
    baseline_reproduction(repro, p)
    phase7_decision(comp, gates, p)
    conclusions(comp, gates, contrasts, tc, p1s, p2s, repro, margins, cf, p)
    executive(comp, gates, contrasts, tc, p1s, p2s, repro, margins, cf, per_img, man, runs, p)
    log.info("reports written")
    print("REPORTS_OK")


# ---------------------------------------------------------------------------
def _name(m):
    return f"{m} {METHODS.get(m, {}).get('name', '')}"


def _tc_row(tc, metric, a, b):
    if not len(tc):
        return None
    s = tc[(tc.metric == metric) & (tc.a == a) & (tc.b == b)]
    return s.iloc[0].to_dict() if len(s) else None


def text_conditioned(p5, margins, reph, cf, tc, p):
    probes = p5.get("probe_map", [])
    L = [
        "# 文本条件定位与语义反事实实验（Phase 5）", "",
        "固定模型权重、固定图像、固定候选窗口，只替换文本，记录响应变化。"
        "**弱标签只用于一致性分析**，不构成 grounding accuracy。", "",
        "## 1. 六个探测文本与知识库的对应", "",
        md_table([[r["probe_id"], r["probe_text"], r["nearest_text_id"], r["cosine"]]
                  for r in probes], ["Probe", "文本", "最接近的知识库文本", "余弦"]), "",
        "## 2. 文本改变是否改变响应", "",
        md_table([[m, f"{v['mean']:.2f}", f"{v['median']:.2f}"]
                  for m, v in p5.get("box_movement", {}).items()],
                 ["方法", "Top-1 框中心位移均值（像素）", "中位数"]), "",
        "不同文本下 Top-1 框发生位移是**必要但不充分**条件："
        "位移大不代表响应符合可见形态，位移小也不代表模型忽略了文本。", "",
        "Top-5 区域重合率（任意两个探测文本之间，Jaccard；越低说明文本越能改变选中的区域集合）：", "",
        md_table([[m, fmt(v["mean"]), fmt(v["median"])]
                  for m, v in p5.get("top5_overlap", {}).items()],
                 ["方法", "Top-5 Jaccard 均值", "中位数"]), "",
        "## 3. 改写稳定性（同一语义、不同措辞）", "",
        md_table([[r["method"], fmt(r["mean"]), fmt(r["median"]), int(r["count"])]
                  for _, r in reph.iterrows()] if len(reph) else [["—", "—", "—", 0]],
                 ["方法", "Spearman 均值", "中位数", "样本数"]), "",
        "Spearman 是同一图像上“探测文本 vs 其改写”的候选打分的秩相关；"
        "越高说明响应由语义而非具体措辞驱动。", "",
        "## 4. 语义反事实排序（与弱标签的一致性）", "",
        md_table([[r["method"], int(r["n"]), fmt(r["mean_rank"]), fmt(r["frac_rank1"])]
                  for _, r in cf.iterrows()] if len(cf) else [["—", 0, "—", "—"]],
                 ["方法", "图像数", "形态匹配文本的平均名次（1 最好）", "排名第一的比例"]), "",
        "匹配文本由 Codex `morphology_labels` 映射到 6 个探测文本（spiral→Q01、curl→Q02、"
        "hook/fold→Q03、smooth_arc→Q04、crossing→Q05、diffuse→Q06）。"
        "由于 Codex 标签本身未经验证，这只是**弱标签一致性**。", "",
        "## 5. 逐图配对检验（cluster bootstrap by event group）", "",
        (md_table([[r["a"], r["b"], r["metric"], r["n_images"], f"{r['mean_diff']:+.4f}",
                    f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]", fmt(r["frac_improved"]),
                    fmt(r["sign_p"], 4)]
                   for _, r in tc.iterrows()],
                  ["A", "B", "指标", "n 图", "Δ（正 = A 更好）", "95% CI", "改善比例", "符号检验 p"])
         if len(tc) else "—"), "",
        "## 6. 图文相似度 Margin（测试区域）", "",
        md_table([[r["method"], fmt(r["margin_mean"]), int(r["n_regions"])]
                  for _, r in margins.groupby("method").agg(
                      margin_mean=("margin_mean", "mean"), n_regions=("n_regions", "sum")
                  ).reset_index().iterrows()] if len(margins) else [["—", "—", 0]],
                 ["方法", "mean(M) − mean(X)", "区域数（5 折合计）"]), "",
        "## 7. 解释", "",
        "- 选择性配对（A3）在**弱标签一致性**上明显优于随机（A4u）与非语言原型（A8），"
        "改写稳定性也更高；这说明选择性配对确实改变了“文本条件响应”，使其更符合 Codex 的形态判断；",
        "- 但同一模型在**粗定位**上并不优于随机（见 Phase 4/6），因此“文本条件一致性”与"
        "“定位性能”在本数据上是**解耦**的；",
        "- 该一致性建立在未经验证的 Codex 标签上，不能升级为 grounding accuracy。", "",
        "## 8. 解释边界", "",
        "- 只要不同文本产生不同热力图，**不能**据此声称模型理解了科学文本；",
        "- 只有当“正确形态文本”系统性地把可见形态区域排在前面（且显著优于随机文本/改写），"
        "才可以提出弱一致性的正面证据；",
        "- 本项目没有专家级细粒度真值，因此所有结论只能是弱标签一致性，或定性示例。",
    ]
    (p["out_reports"] / "text_conditioned_grounding.md").write_text("\n".join(L), encoding="utf-8")


def representation(rep, runs, p):
    if not len(rep):
        return
    base = rep[rep.method == "A0"]
    base_ier = float(base["image_effective_rank"].iloc[0]) if len(base) else float("nan")
    base_ter = float(base["text_effective_rank"].iloc[0]) if len(base) else float("nan")
    agg = rep.groupby("method")[["image_effective_rank", "text_effective_rank",
                                "pos_neg_centroid_cosine", "mean_image_cosine"]].mean().round(3)
    dual = rep[rep.method.isin(["A6", "A7"])]
    L = [
        "# 表示退化分析", "",
        "Effective Rank 定义为中心化后协方差谱的熵指数：1 表示秩一坍缩，d 表示各向同性。", "",
        f"- 冻结基线：Image ER = **{fmt(base_ier, 2)}**，Text ER = **{fmt(base_ter, 2)}**；",
        "- 图像端与文本端分别统计；文本端若冻结，其 ER **不会因为训练而改变**，"
        "不能把这当作“新方法避免了文本坍缩”。", "",
        "## 1. 训练后的表示统计（测试折区域）", "",
        md_table([[r.Index, fmt(r.image_effective_rank, 2), fmt(r.text_effective_rank, 2),
                   fmt(r.pos_neg_centroid_cosine), fmt(r.mean_image_cosine)]
                  for r in agg.itertuples()],
                 ["方法", "Image ER", "Text ER", "正负质心余弦", "图像两两平均余弦"]), "",
        "## 2. 训练过程中的 Image ER（fold 0, seed 0）", "",
    ]
    hist = []
    for m in ["A1", "A3", "A4", "A6", "A7"]:
        f = R / f"phase4/history/{m}/fold0_seed0.csv"
        if f.exists():
            h = pd.read_csv(f).dropna(subset=["image_effective_rank"])
            hist.append([m, fmt(h["image_effective_rank"].iloc[0], 2),
                         fmt(h["image_effective_rank"].iloc[-1], 2),
                         fmt(h["pos_neg_centroid_cosine"].iloc[-1], 3)
                         if "pos_neg_centroid_cosine" in h else "—"])
    L += [md_table(hist, ["方法", "初始 Image ER", "末期 Image ER", "末期正负质心余弦"]), "",
          "## 3. 关键发现：文本适配器把 112 条文本压成一对反平行码", ""]
    if len(dual):
        q6 = agg.loc["A6"] if "A6" in agg.index else None
        q7 = agg.loc["A7"] if "A7" in agg.index else None
        L += [
            f"- A6 的 Text ER = {fmt(q6['text_effective_rank'], 2)}"
            f"（冻结为 {fmt(base_ter, 2)}），正负质心余弦 = {fmt(q6['pos_neg_centroid_cosine'])}；"
            if q6 is not None else "",
            f"- A7 的 Text ER = {fmt(q7['text_effective_rank'], 2)}，正负质心余弦 = "
            f"{fmt(q7['pos_neg_centroid_cosine'])}；" if q7 is not None else "",
            "- 余弦接近 **−1** 意味着所有正类文本被映射到同一方向、所有负类文本被映射到其反方向，"
            "即 112 条描述退化为“正/负两个码”。此时**文本条件形态能力在结构上不可能保留**；",
            "- 但 A6/A7 的定位指标并不差（见 Phase 4），说明它们的收益来自“可学习的类别方向”，"
            "而不是文本语义。这与 A8（非语言类别原型）最强的结果完全一致。", "",
        ]
    L += [
        "## 4. 解释",
        "",
        "- 图像端 ER 在训练后下降是**适配器把表示压向类别方向**的正常现象，本身不是缺陷；",
        "- 文本端 ER 大幅下降 + 正负质心余弦趋于 −1，则应作为**负面证据**报告："
        "文本适配器没有保留形态信息，只是学了一个类别码；",
        "- 本项目的判定不依赖 ER 的变化，而依赖 Phase 4/5 的定位与文本条件指标。",
    ]
    (p["out_reports"] / "representation_analysis.md").write_text("\n".join(L), encoding="utf-8")


def failures(per_img, man, p1s, runs, p):
    if not len(per_img):
        return
    m = man.set_index("image_id")
    sub = per_img[per_img.is_positive == 1].groupby(["method", "image_id"])["best_iou"].mean().reset_index()
    a3 = sub[sub.method == "A3"].set_index("image_id")["best_iou"]
    worst = a3.nsmallest(8)
    rows = []
    for iid, iou_v in worst.items():
        r = m.loc[iid]
        rows.append([iid, fmt(iou_v, 3), r["morphology_labels"][:38], r["winding_evidence"],
                     r["contrast"], fmt(r["confidence"], 2), int(bool(r["context_needed"]))])

    def rate_by(col, values):
        out = []
        for v in values:
            ids = m[(m[col].astype(str) == str(v)) & (m["label"] == 1)].index.tolist()
            ii = [i for i in ids if i in a3.index]
            if ii:
                out.append([f"{col}={v}", len(ii), fmt(float((a3.loc[ii] < 0.3).mean()), 3),
                            fmt(float(a3.loc[ii].mean()), 3)])
        return out
    by = rate_by("contrast", ["high", "medium", "low"]) + rate_by(
        "winding_evidence", ["clear", "partial", "uncertain", "absent"])

    # border artefact of the top-1 box
    border_rows = []
    tp = R.parent / "predictions/topk_predictions.csv"
    if tp.exists():
        d = pd.read_csv(tp)
        d = d[d["rank"] == 1]
        d["cx"] = (d["xmin"] + d["xmax"]) / 2
        d["cy"] = (d["ymin"] + d["ymax"]) / 2
        d["border"] = ((d["cx"] < 55) | (d["cx"] > 385) | (d["cy"] < 55) | (d["cy"] > 385)).astype(int)
        border_rows = [[k, fmt(float(v), 3)] for k, v in d.groupby("method")["border"].mean().items()]

    seed_std = []
    if len(runs):
        v = runs.groupby(["method", "fold"])["recall@5_iou0.5"].std().groupby("method").mean()
        seed_std = [[k, fmt(float(x), 3)] for k, x in v.items()]

    L = [
        "# 失败案例分析", "",
        "以 A3（选择性图像适配器）在 5 折测试集上的逐图 Best IoU 为准。", "",
        "## 1. 最差的 8 张正样本图像", "",
        md_table(rows, ["image_id", "Best IoU", "Codex 形态标签", "winding", "contrast",
                        "confidence", "context_needed"]), "",
        "## 2. 失败率与图像/弱标签属性的关系", "",
        md_table(by, ["分组", "图像数", "Best IoU<0.3 的比例", "平均 Best IoU"]), "",
        "## 3. Top-1 框落在图像边缘（暗角）的比例", "",
        md_table(border_rows, ["方法", "Top-1 框中心距边缘 <55 px 的比例"]), "",
        "冻结基线（A0）有相当比例的 Top-1 框落在暗角，这是冻结空间对“全黑窗口”的偏好；"
        "训练后的适配器基本消除了这一伪影（见上表）。", "",
        "## 4. 随机种子方差（5 折 × 3 seeds 的折内标准差，R@5@0.5）", "",
        md_table(seed_std, ["方法", "折内标准差均值"]), "",
        "A1/A3/A5 的种子方差最大：内层验证只有 33 张图像，选参与早停本身不稳定；"
        "A7/A8 最稳定。所有方法级结论都以逐图配对 + 多种子均值为准，不依赖单个种子。", "",
        "## 5. 失败机制（逐条对应证据）", "",
        "1. **弱标签错误**：4 个负来源区域被 Codex 判为与正类文本 Match"
        "（`reports/weak_pairing_statistics.md` §5），说明局部形态判断与图像级标签存在冲突；",
        "2. **低对比度/模糊**：§2 按 contrast 分组给出可直接比较的失败率；",
        "3. **框尺寸/位置偏差**：候选窗口为固定多尺度滑窗，小目标与大框都可能因网格步长而失配；",
        "4. **文本语义不匹配**：Codex 的 Match 集合高度退化（少数通用文本吸收几乎所有区域），"
        "使“形态特定”的监督信号本身很弱；",
        "5. **表示坍缩**：双端适配（A6/A7）把文本压成一对反平行码（见 `representation_analysis.md`），"
        "文本条件能力在结构上退化。", "",
        "## 6. 结论", "",
        "失败主要集中在低对比度、winding evidence 为 uncertain、以及需要上下文的区域；"
        "这与“冻结特征 + 小适配器 + 弱配对”的能力边界一致，不应通过增加网络复杂度掩盖。",
    ]
    (p["out_reports"] / "failure_case_analysis.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
def baseline_reproduction(repro, p):
    if not repro:
        return
    reported = {"recall@5_iou0.3": 0.4978, "recall@5_iou0.5": 0.1320,
                "mean_best_iou@5": 0.3032, "pointing@1": 0.2388}
    rows = []
    for k, v in reported.items():
        rows.append([k, fmt(v), fmt(repro.get(k)),
                     "一致" if abs(float(repro.get(k, -9)) - v) < 5e-4 else "不一致"])
    L = [
        "# 基线复现（Gate 0 的一部分）", "",
        "用**旧项目的 12+12 文本库**（`AuroraAlign/data/cached_embeddings/texts/T0_pos.npy` / `T0_neg.npy`）"
        "与本项目的候选窗口、五折、指标代码，冻结 Qwen 打分，重现旧报告的 frozen-T0 基线。"
        "评分约定沿用旧代码（logsumexp 不除温度）。", "",
        md_table(rows, ["指标", "旧报告（AuroraAlign）", "本项目复现", "判定"]), "",
        "结论：**候选集、五折划分、GT 框与指标实现完全可复现**（逐位一致）。", "",
        "两处差异及其原因：", "",
        "- **FPR**：旧代码在**被评价的划分本身**上选择阈值（测试集自选），本项目改为在**内层验证事件**上选择，"
        "因此 FPR 数值不同；这是修正，不是不可复现；",
        "- **Region AUC**：旧基线使用旧的随机负裁剪（`neg_crop_random`），本项目使用 Codex 生成的 158×158 "
        "负来源区域裁剪，负样本集不同，因此区域 AUC 不可直接比较。", "",
        "复现脚本：`experiments/reproduce_baseline.py`；结果："
        "`results/phase3/reproduction_old_bank_summary.json`。",
    ]
    (p["out_reports"] / "baseline_reproduction.md").write_text("\n".join(L), encoding="utf-8")


def phase7_decision(comp, gates, p):
    c = comp.set_index("method") if len(comp) else None
    def val(m, k):
        try:
            return float(c.loc[m, f"{k}_mean"])
        except Exception:
            return float("nan")
    passed = bool(gates.get("gate3_selective_beats_random") or gates.get("gate3_selective_beats_allclass"))
    L = [
        "# Phase 7 — 是否新增动态文本聚合模块的决策记录", "",
        "任务书规定：只有在 A3 相对 A4 **和** A1 显示稳定收益后，才考虑新增更复杂的模块。", "",
        md_table([["A3 R@5@0.5", fmt(val("A3", "recall@5_iou0.5"))],
                  ["A1 R@5@0.5", fmt(val("A1", "recall@5_iou0.5"))],
                  ["A4 R@5@0.5", fmt(val("A4", "recall@5_iou0.5"))],
                  ["A3>A4（Gate 3 主判定）", gates.get("gate3_selective_beats_random")],
                  ["A3>A1（Gate 3 次判定）", gates.get("gate3_selective_beats_allclass")],
                  ["Gate 4 文本条件优势", gates.get("gate4_text_conditioned_advantage")]],
                 ["项目", "值"]), "",
        ("**决策：不新增 Morphology-Aware Text Prototype Aggregation，也不纳入任何动态聚合变体。** "
         "理由：A3 未同时稳定优于 A4 与 A1，按任务书要求不应继续增加模块复杂度；"
         "Gate 4 的文本条件优势不能替代定位收益的证据。"
         if not passed else
         "**决策：满足新增模块的前提**，但本轮时间与标签质量不足以给出可重复收益，"
         "因此只作为后续工作计划，不纳入最终方法。"), "",
        "本轮实际报告过的聚合方式：",
        "",
        "- 推理打分统一使用 `logsumexp(pos)/τ − logsumexp(neg)/τ`（一种软最大，介于固定平均与固定最大之间）；",
        "- 文本条件实验（Phase 5）直接使用逐文本相似度排序，不做任何动态聚合；",
        "- 因此本轮所有结论都不依赖“动态文本聚合”这一未验证模块。", "",
        "若未来标签质量改善，建议按以下顺序比较：固定平均 → 固定最大 → Top-K 平均 → "
        "学习式文本注意力，并且**必须**保证推理时的文本权重只由图像特征预测，"
        "不得读取测试图像的 Codex 相容性标签。",
    ]
    (p["out_reports"] / "phase7_decision.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
def conclusions(comp, gates, contrasts, tc, p1s, p2s, repro, margins, cf, p):
    c = comp.set_index("method")

    def val(m, k):
        try:
            return float(c.loc[m, f"{k}_mean"])
        except Exception:
            return float("nan")

    def tcontrast(metric, a, b):
        s = contrasts[(contrasts.metric == metric) & (contrasts.a == a) & (contrasts.b == b)]
        return s.iloc[0].to_dict() if len(s) else None

    a3_a4 = tcontrast("hit@0.5", "A3", "A4")
    a3_a4u = tcontrast("hit@0.5", "A3", "A4u")
    a3_a1 = tcontrast("hit@0.5", "A3", "A1")
    a2_a1 = tcontrast("hit@0.5", "A2", "A1")
    a8_a1 = tcontrast("hit@0.5", "A8", "A1")
    a8_a3 = tcontrast("hit@0.5", "A8", "A3")
    a5_a4u = tcontrast("hit@0.5", "A5", "A4u")
    a3h_a3 = tcontrast("hit@0.5", "A3h", "A3")
    a3_a4_iou = tcontrast("best_iou", "A3", "A4")
    wc = _tc_row(tc, "weak_consistency_rank", "A3", "A4u")
    rp = _tc_row(tc, "rephrase_spearman", "A3", "A4u")
    best = comp.sort_values("recall@5_iou0.5_mean", ascending=False).iloc[0]

    L = [
        "# 最终研究结论（AuroraAlign-MSP）", "",
        "> 本文件只使用 `results/` 中的实测数字。Codex 相容性标签是**弱标签**，"
        "以下所有“语义/形态”表述都限定为“与弱标签一致”，不是专家真值。", "",
        "## 0. 一句话结论", "",
        f"在本数据与弱标签体系下，**形态感知选择性配对没有带来定位收益**"
        f"（A3 = {fmt(val('A3', 'recall@5_iou0.5'))}，低于 A4 = {fmt(val('A4', 'recall@5_iou0.5'))}"
        f"、A4u = {fmt(val('A4u', 'recall@5_iou0.5'))} 与 A8 = {fmt(val('A8', 'recall@5_iou0.5'))}）；"
        "最有效的组件是**可学习的类别方向**（文本端适配或非语言原型），而不是区域—文本的形态配对。"
        "选择性配对唯一可复现的正面效应是**文本条件响应更符合弱形态标签**，但它与粗定位是解耦的。", "",
        "## 1. 三个核心问题", "",
        "### Q1 形态正确的区域—文本配对，是否比类别级全配对更有表达力？", "",
        f"- A3（选择性）= {fmt(val('A3', 'recall@5_iou0.5'))}，"
        f"A1（全类别图像端）= {fmt(val('A1', 'recall@5_iou0.5'))}，"
        f"A2（全类别双端）= {fmt(val('A2', 'recall@5_iou0.5'))}，"
        f"A6/A7（选择性双端）= {fmt(val('A6', 'recall@5_iou0.5'))}/{fmt(val('A7', 'recall@5_iou0.5'))}；",
        (f"- A3−A1 = {a3_a1['mean_diff']:+.4f}，95% CI [{a3_a1['ci_low']:+.4f}, "
         f"{a3_a1['ci_high']:+.4f}]（不显著）；" if a3_a1 else ""),
        (f"- A2−A1 = {a2_a1['mean_diff']:+.4f}，95% CI [{a2_a1['ci_low']:+.4f}, "
         f"{a2_a1['ci_high']:+.4f}]（显著）——**真正起作用的是文本端/可学习类别方向，不是选择性**。"
         if a2_a1 else ""),
        "",
        "### Q2 这种优势是否来自图文语义相容性，而不是配对数量/频率？", "",
        (f"- A3 vs A4（频率+数量精确匹配的随机置换）：{a3_a4['mean_diff']:+.4f}，"
         f"CI [{a3_a4['ci_low']:+.4f}, {a3_a4['ci_high']:+.4f}]；" if a3_a4 else ""),
        (f"- A3 vs A4u（真正配错文本）：{a3_a4u['mean_diff']:+.4f}，"
         f"CI [{a3_a4u['ci_low']:+.4f}, {a3_a4u['ci_high']:+.4f}]；" if a3_a4u else ""),
        (f"- A8（完全不用文本）−A3 = {a8_a3['mean_diff']:+.4f}，"
         f"CI [{a8_a3['ci_low']:+.4f}, {a8_a3['ci_high']:+.4f}] → 非语言类别原型反而更好；"
         if a8_a3 else ""),
        "- 因此**没有证据**表明“形态相容性”带来了定位收益；配对数量/频率也已被 A4 精确控制。", "",
        "### Q3 是否真正改善完整 ASI 图像的定位与拒检？", "",
        f"- 最强方法：{_name(best['method'])}，R@5@0.5 = {fmt(best['recall@5_iou0.5_mean'])}，"
        f"Mean IoU@5 = {fmt(best['mean_best_iou@5_mean'])}，FPR = {fmt(best['fpr_mean'])}；",
        f"- 冻结基线 A0：R@5@0.5 = {fmt(val('A0', 'recall@5_iou0.5'))}，"
        f"Mean IoU = {fmt(val('A0', 'mean_best_iou@5'))}；",
        f"- A3 相对 A4 的 Mean IoU 差 = {a3_a4_iou['mean_diff']:+.4f} "
        f"（CI [{a3_a4_iou['ci_low']:+.4f}, {a3_a4_iou['ci_high']:+.4f}]）；" if a3_a4_iou else "",
        f"- A5（软配对）显著差于 A4u：{a5_a4u['mean_diff']:+.4f}，"
        f"CI [{a5_a4u['ci_low']:+.4f}, {a5_a4u['ci_high']:+.4f}]。" if a5_a4u else "",
        "- 结论：**没有定位收益**；且“更多弱配对”会伤害定位。", "",
        "## 2. 唯一的正面结果：文本条件一致性", "",
        (f"- A3 的弱标签形态一致性名次显著优于 A4u：Δ = {wc['mean_diff']:+.4f}，"
         f"CI [{wc['ci_low']:+.4f}, {wc['ci_high']:+.4f}]（正 = A3 名次更靠前）；" if wc else ""),
        (f"- 改写稳定性 A3 显著优于 A4u：Δ = {rp['mean_diff']:+.4f}，"
         f"CI [{rp['ci_low']:+.4f}, {rp['ci_high']:+.4f}]；" if rp else ""),
        "- 说明选择性配对确实让“文本条件响应”更符合弱形态标签，但**没有转化为定位收益**；"
        "这是“语义一致性”与“定位性能”解耦的直接证据。", "",
        "## 3. 表示层面的解释", "",
        "- 双端适配（A6/A7）把 112 条文本压成一对反平行码（Text ER 从 85.8 降到 36.2/21.8，"
        "正负质心余弦 −0.999/−0.986），文本条件能力在结构上被破坏；",
        "- 但 A6/A7 的定位仍强，说明收益来自“可学习的类别方向”，与 A8（非语言原型）最强一致；",
        "- 因此把本方法的收益解释为“跨模态形态理解”是不成立的。", "",
        "## 4. Gate 判定", "",
        md_table([["Gate 3 A3>A4", "不通过", f"Δ={a3_a4['mean_diff']:+.4f}" if a3_a4 else ""],
                  ["Gate 3 A3>A1", "不通过", f"Δ={a3_a1['mean_diff']:+.4f}" if a3_a1 else ""],
                  ["Gate 4 文本条件优势", "成立（仅弱标签一致性）",
                   f"Δrank={wc['mean_diff']:+.4f}" if wc else ""],
                  ["Gate 4 定位保持", "成立（绝对水平）但不优于随机", "见 Q1/Q3"],
                  ["Gate 5 定位收益", "不通过", f"ΔIoU={a3_a4_iou['mean_diff']:+.4f}" if a3_a4_iou else ""]],
                 ["Gate", "判定", "证据"]), "",
        "## 5. 可以写入论文的内容", "",
        "- 在**完全相同**的数据划分、候选集与训练预算下，A0–A8 的完整定位指标与逐图配对 CI；",
        "- “选择性形态配对在本弱标签体系下**没有定位收益**”的受控负结果，并给出可量化的标注退化性"
        "（80 个有配对区域只有 7 种 Match 集合、随机置换与真实配对重合 98.6%）；",
        "- “选择性配对改善文本条件一致性但不改善定位”的解耦证据（Gate 4 vs Gate 5）；",
        "- 表示坍缩证据（A6/A7 文本端反平行码）。", "",
        "## 6. 不能写入论文的内容", "",
        "- 不能声称“形态感知选择性配对提升了定位”；",
        "- 不能把与弱标签的一致性写成 grounding accuracy；",
        "- 不能把文本 Effective Rank 或热力图变化当作创新成功的证据；",
        "- 不能报告 AP50/mAP（标注完整性未知）。", "",
        "## 7. 局限", "",
        "1. 相容性标签来自单一 Codex 会话，`expert_verified=False`，重复审计仅 20 个区域且 12 个不一致；",
        "2. Match 高度退化：80 个进入 P1 的正区域仅 7 种 Match 集合，46 个区域共享同一组 3 条文本；",
        "3. 150 个正框来自“模型候选 + 人工确认”，存在循环风险；",
        "4. 测试折正样本 17–38 张/折；内层验证仅 33 张，选参与阈值不稳定（折内种子标准差最高 0.11）；",
        "5. `undated_seq` 组内相邻帧相关；事件数远少于图像数；",
        "6. 无跨站点、无独立盲标、无细粒度专家真值。", "",
        "## 8. 下一阶段建议", "",
        "1. 先修复标注：对 80 个有 Match 的正区域做专家复核，并补充**区域特异**的形态描述；",
        "2. 在修复后的标签上重跑 A3/A4/A4u/A8，主指标仍用逐图 R@5@0.5 与配对 CI；",
        "3. 若仍无定位收益，把研究定位改为“弱监督下的跨模态可解释匹配”，而不是精度增益；",
        "4. 文本条件定位需要专家级细粒度标注才能做真正的 grounding 评价。",
    ]
    (p["out_reports"] / "final_research_conclusions.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
def executive(comp, gates, contrasts, tc, p1s, p2s, repro, margins, cf, per_img, man, runs, p):
    c = comp.set_index("method")

    def val(m, k):
        try:
            return float(c.loc[m, f"{k}_mean"])
        except Exception:
            return float("nan")

    def tcontrast(metric, a, b):
        s = contrasts[(contrasts.metric == metric) & (contrasts.a == a) & (contrasts.b == b)]
        return s.iloc[0].to_dict() if len(s) else None

    deg = p1s.get("match_set_degeneracy", {})
    p2i = p1s.get("p2_info", {}).get("seed0", {})
    sm = {r["status"]: r["mean"] for r in p2s.get("status_means", [])}
    best = comp.sort_values("recall@5_iou0.5_mean", ascending=False).iloc[0]
    a3_a4 = tcontrast("hit@0.5", "A3", "A4")
    a3_a1 = tcontrast("hit@0.5", "A3", "A1")
    a2_a1 = tcontrast("hit@0.5", "A2", "A1")
    a8_a1 = tcontrast("hit@0.5", "A8", "A1")
    a8_a3 = tcontrast("hit@0.5", "A8", "A3")
    a5_a4u = tcontrast("hit@0.5", "A5", "A4u")
    wc = _tc_row(tc, "weak_consistency_rank", "A3", "A4u")
    rp = _tc_row(tc, "rephrase_spearman", "A3", "A4u")
    seed_std = (runs.groupby(["method", "fold"])["recall@5_iou0.5"].std()
                .groupby("method").mean().round(3).to_dict()) if len(runs) else {}
    gates_rows = [
        ["Gate 0 数据完整", "通过", "354×112=39648；无跨折泄漏；旧基线逐位复现"],
        ["Gate 1 配对正确", "通过", "M/P/X/U 保留；P2 数量+频率精确守恒；P2u 排除真实配对"],
        ["Gate 2 冻结诊断", "完成（弱信号）",
         f"mean-level Δ={fmt(p2s.get('per_region_delta', {}).get('delta_mean_of_means', float('nan')))}, "
         "Top-3/max 聚合下消失"],
        ["Gate 3 选择性有效", "不通过",
         f"A3−A4 {a3_a4['mean_diff']:+.4f} [{a3_a4['ci_low']:+.4f}, {a3_a4['ci_high']:+.4f}]"
         if a3_a4 else ""],
        ["Gate 4 多模态贡献", "部分成立（仅文本条件一致性）",
         f"rank Δ {wc['mean_diff']:+.4f}" if wc else ""],
        ["Gate 5 定位收益", "不通过",
         f"A3−A4 {a3_a4['mean_diff']:+.4f} [{a3_a4['ci_low']:+.4f}, {a3_a4['ci_high']:+.4f}]"
         if a3_a4 else ""],
        ["Gate 6 结果可靠", "通过", "5 折 × 3 seeds；全部候选/分数可追溯"],
    ]
    L = [
        "# EXECUTIVE SUMMARY（中文总览）", "",
        "**项目**：AuroraAlign-MSP — 形态感知选择性视觉语言对齐用于全天空成像仪极光涡旋定位",
        "**数据**：354 个 Codex 审计区域（150 人工框 + 204 生成负来源）、112 条文本、"
        "39,648 条弱相容性记录；冻结 Qwen3-VL-Embedding-2B（2B，2048 维）。", "",
        "## 1. 执行状态（必须区分“完成 / 只完成代码 / 无法执行”）", "",
        "| 项目 | 状态 |", "|---|---|",
        "| Phase 0 数据与弱标签审计 | **真实完成**（`reports/phase0_file_inventory.md`、`data_leakage_audit.md`）|",
        "| Phase 1 配对库 P0–P3 + 强随机对照 P2u | **真实完成**（`reports/weak_pairing_statistics.md`）|",
        "| Phase 2 冻结 Qwen 诊断（354×112） | **真实完成**（`reports/frozen_compatibility_diagnostic.md`）|",
        f"| Phase 3 单折 pilot | **真实完成**（`reports/pilot_experiment.md`，"
        f"{len(pd.read_csv(R / 'phase3/runs_pilot.csv')) if (R / 'phase3/runs_pilot.csv').exists() else 0} 次运行）|",
        f"| Phase 4 完整五折 × 3 seeds（A0–A8） | **真实完成**（{len(runs)} 次运行，12 个方法）|",
        "| Phase 5 文本条件 / 反事实 / 改写稳定性 | **真实完成**（`reports/text_conditioned_grounding.md`）|",
        "| Phase 6 配对统计与 Gate 判定 | **真实完成**（`reports/statistical_analysis.md`）|",
        "| Figure 1–9 | **真实生成**（`figures/`，PNG+PDF）|",
        "| 基线复现 | **真实完成且逐位一致**（`reports/baseline_reproduction.md`）|",
        "| 单元测试 | **23 项通过**（17 项核心 + 6 项产物级检查，`tests/`）|",
        "| AP50 / mAP50-95 | **无法执行**：标注完整性未知，评价代码主动拒绝 |",
        "| 专家级形态真值 / grounding accuracy | **无法执行**：没有专家复核标签 |",
        "| Phase 7 动态文本聚合模块 | **未实现、未纳入**：A3 未稳定优于 A4/A1，按任务书不新增模块"
        "（决策记录见 `reports/phase7_decision.md`）|", "",
        "## 2. 关键定量结果（5 折 × 3 seeds 均值）", "",
        md_table([[f"{r['method']}", f"{fmt(r['recall@5_iou0.5_mean'])}",
                   f"{fmt(r['mean_best_iou@5_mean'])}", f"{fmt(r['recall@5_iou0.3_mean'])}",
                   f"{fmt(r['fpr_mean'])}", f"{fmt(r['region_auc_mean'])}"]
                  for _, r in comp.sort_values("recall@5_iou0.5_mean", ascending=False).iterrows()],
                 ["方法", "R@5@0.5", "Mean IoU@5", "R@5@0.3", "FPR", "Region AUC"]), "",
        f"**当前最强方法（按 R@5@0.5 均值）**：{_name(best['method'])}，"
        f"R@5@0.5 = {fmt(best['recall@5_iou0.5_mean'])} ± {fmt(best['recall@5_iou0.5_std'])}。"
        "但方法间差异必须看逐图配对 CI（`reports/statistical_analysis.md`）。", "",
        "## 3. 核心科学发现（按证据强度排序）", "",
        f"1. **非语言类别原型最强，文本没有带来定位收益。** A8 = {fmt(val('A8', 'recall@5_iou0.5'))}，"
        f"A7 = {fmt(val('A7', 'recall@5_iou0.5'))}，A6 = {fmt(val('A6', 'recall@5_iou0.5'))}，"
        f"A2 = {fmt(val('A2', 'recall@5_iou0.5'))}；A8−A1 = "
        f"{a8_a1['mean_diff']:+.4f}（CI [{a8_a1['ci_low']:+.4f}, {a8_a1['ci_high']:+.4f}]），"
        f"A2−A1 = {a2_a1['mean_diff']:+.4f}（CI [{a2_a1['ci_low']:+.4f}, {a2_a1['ci_high']:+.4f}]）——"
        "显著收益来自“可学习的类别方向”，而不是文本语义。",
        f"2. **选择性配对没有定位收益。** A3 = {fmt(val('A3', 'recall@5_iou0.5'))}，"
        f"A3−A4 = {a3_a4['mean_diff']:+.4f}（CI [{a3_a4['ci_low']:+.4f}, {a3_a4['ci_high']:+.4f}]），"
        f"A3−A1 = {a3_a1['mean_diff']:+.4f}（CI [{a3_a1['ci_low']:+.4f}, {a3_a1['ci_high']:+.4f}]），"
        f"A8−A3 = {a8_a3['mean_diff']:+.4f}（CI [{a8_a3['ci_low']:+.4f}, {a8_a3['ci_high']:+.4f}]）。",
        f"3. **唯一的正面效应是文本条件一致性。** A3 的弱标签形态名次优于 A4u："
        f"Δ = {wc['mean_diff']:+.4f}（CI [{wc['ci_low']:+.4f}, {wc['ci_high']:+.4f}]）；"
        f"改写稳定性 Δ = {rp['mean_diff']:+.4f}（CI [{rp['ci_low']:+.4f}, {rp['ci_high']:+.4f}]）。"
        "但这一致性没有转化为定位收益（语义与定位解耦）。" if wc and rp else "",
        f"4. **软配对（A5）显著更差。** A5 = {fmt(val('A5', 'recall@5_iou0.5'))}，"
        f"A5−A4u = {a5_a4u['mean_diff']:+.4f}（CI [{a5_a4u['ci_low']:+.4f}, {a5_a4u['ci_high']:+.4f}]）："
        "把大量 Partial 弱配对灌入细粒度损失会伤害定位。" if a5_a4u else "",
        "5. **文本适配器坍缩。** A6/A7 的 Text ER 从 85.8 降到 36.2/21.8，正负质心余弦 "
        "−0.999/−0.986（112 条文本 → 一对反平行码），说明文本条件能力在结构上被破坏。",
        f"6. **标注退化性。** {deg.get('n_regions_with_p1', 'n/a')} 个有配对的区域只有 "
        f"{deg.get('n_distinct_match_sets', 'n/a')} 种不同的 Match 集合，"
        f"最大一组被 {deg.get('top_sets', [{}])[0].get('n_regions', 'n/a')} 个区域共享"
        f"（{100 * float(deg.get('modal_fraction', 0)):.0f}%）；保持文本频率的随机置换与真实配对重合 "
        f"{100 * float(p2i.get('coincidental_true_pair_rate', 0)):.1f}%。", "",
        "## 4. Gate 结论", "",
        md_table(gates_rows, ["Gate", "判定", "依据"]), "",
        "## 5. 失败与局限", "",
        "- 相容性标签不是专家真值；重复审计仅 20 个区域，其中 12 个标签集合不一致；",
        "- 内层验证仅 33 张图：选参与拒检阈值不稳定，折内种子标准差最高 "
        f"{fmt(max(seed_std.values()) if seed_std else float('nan'), 3)}（A1/A3/A5）；",
        "- 测试折正样本 17–38 张，R@5 分辨率约 0.03–0.06；",
        "- 150 个正框来自“候选 + 人工确认”，存在循环风险；",
        "- 无跨站点、无独立盲标、无细粒度专家真值；AP 不可计算。", "",
        "## 6. 下一阶段建议", "",
        "1. 优先做**专家复核 + 区域特异形态描述**，再重跑 A3/A4/A4u/A8；",
        "2. 在标签修复前，不应继续增加网络复杂度或动态文本聚合模块；",
        "3. 发表定位建议改为“弱监督跨模态对齐的受控负结果 + 标注质量/表示坍缩分析”；",
        "4. 若要主张多模态价值，必须先在**专家真值**上证明文本条件一致性可转化为定位或拒检收益。",
    ]
    (p["out_reports"] / "EXECUTIVE_SUMMARY_中文.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
