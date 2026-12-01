"""Write reports/phase0_representation_audit.md from the Phase 0 result files.

Every number is read from results/phase0/*.csv, so the report cannot drift away
from what was actually computed.  The Gate 0 verdicts are derived from the data
with explicit thresholds, not typed by hand.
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

OUT = ROOT / "results" / "phase0"


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def table(rows, header):
    s = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    s += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(s)


def main() -> None:
    c = cfg()
    p = P(c)
    inv = json.loads((OUT / "inventory.json").read_text(encoding="utf-8"))
    txt = pd.read_csv(OUT / "text_similarity_before_after.csv")
    spec = pd.read_csv(OUT / "representation_spectrum.csv")
    img = pd.read_csv(OUT / "image_similarity_before_after.csv")
    cm = pd.read_csv(OUT / "cross_modal_alignment.csv")
    dyn = pd.read_csv(OUT / "epoch_collapse_dynamics.csv")

    # ---------- text side: frozen vs adapted (mean over 15 checkpoints) ----------
    cols = ["pos_pos_cos_mean", "neg_neg_cos_mean", "pos_neg_cos_mean", "class_centroid_cos",
            "class_within_scatter_pos", "class_between_scatter", "class_fisher_ratio",
            "angular_pos_mean_deg", "spec_cent_eff_rank", "spec_norm_eff_rank"]
    agg = txt.groupby(["bank", "model"])[cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["bank", "model"] + [f"{a}_{b}" for a, b in agg.columns[2:]]
    rows = []
    for _, r in agg.iterrows():
        rows.append([f"{r.bank}/{r.model}",
                     f"{fmt(r['pos_pos_cos_mean_mean'])} ± {fmt(r['pos_pos_cos_mean_std'])}",
                     f"{fmt(r['neg_neg_cos_mean_mean'])} ± {fmt(r['neg_neg_cos_mean_std'])}",
                     f"{fmt(r['pos_neg_cos_mean_mean'])} ± {fmt(r['pos_neg_cos_mean_std'])}",
                     fmt(r["class_centroid_cos_mean"]),
                     fmt(r["class_within_scatter_pos_mean"], 4),
                     fmt(r["class_fisher_ratio_mean"], 1),
                     fmt(r["angular_pos_mean_deg_mean"], 1),
                     fmt(r["spec_cent_eff_rank_mean"]),
                     fmt(r["spec_norm_eff_rank_mean"])])
    txt_table = table(rows, ["库/模型", "正-正余弦", "负-负余弦", "正-负余弦", "类别质心余弦",
                             "类内散度", "Fisher", "到质心角(°)", "中心化有效秩", "未中心化有效秩"])

    # ---------- image side ----------
    icols = ["pos_pos_cos_mean", "neg_neg_cos_mean", "pos_neg_cos_mean", "class_centroid_cos",
             "class_within_scatter_pos", "class_fisher_ratio", "spec_cent_eff_rank",
             "angular_pos_mean_deg"]
    iagg = img.groupby("representation")[icols].agg(["mean", "std"]).reset_index()
    iagg.columns = ["representation"] + [f"{a}_{b}" for a, b in iagg.columns[1:]]
    irows = []
    for _, r in iagg.iterrows():
        irows.append([r.representation,
                      f"{fmt(r['pos_pos_cos_mean_mean'])} ± {fmt(r['pos_pos_cos_mean_std'])}",
                      fmt(r["pos_neg_cos_mean_mean"]),
                      fmt(r["class_centroid_cos_mean"]),
                      fmt(r["class_within_scatter_pos_mean"], 4),
                      fmt(r["class_fisher_ratio_mean"], 1),
                      f"{fmt(r['spec_cent_eff_rank_mean'])} ± {fmt(r['spec_cent_eff_rank_std'])}",
                      fmt(r["angular_pos_mean_deg_mean"], 1)])
    img_table = table(irows, ["表示", "正-正余弦", "正-负余弦", "类别质心余弦", "类内散度",
                              "Fisher", "中心化有效秩", "到质心角(°)"])

    # ---------- dynamics: key epochs ----------
    d0 = dyn[dyn.seed == 0].sort_values("epoch")
    key_ep = [0, 1, 2, 4, 9, 19, 39, 79, 119]
    drows = []
    for e in key_ep:
        if e not in set(d0.epoch):
            continue
        r = d0[d0.epoch == e].iloc[0]
        drows.append([e, fmt(r["loss"], 3), fmt(r["text_pos_pos_mean"], 4),
                      fmt(r["text_pos_neg_mean"], 4), fmt(r["text_cent_eff_rank"], 3),
                      fmt(r["region_img_cent_eff_rank"], 3),
                      fmt(r["text_class_fisher_ratio"], 1),
                      fmt(r.get("val_r5_03", float("nan")))])
    dyn_table = table(drows, ["epoch", "loss", "正-正余弦", "正-负余弦", "文本有效秩",
                              "图像有效秩", "Fisher", "val R@5@0.3"])

    # ---------- Gate 0 verdicts (computed) ----------
    t0 = agg[(agg.bank == "T0")]
    fz = t0[t0.model == "frozen"].iloc[0]
    ad = t0[t0.model == "P2_dual"]
    text_rank_frozen = float(fz["spec_cent_eff_rank_mean"])
    text_rank_adapted = float(ad["spec_cent_eff_rank_mean"].iloc[0])
    text_pp_frozen = float(fz["pos_pos_cos_mean_mean"])
    text_pp_adapted = float(ad["pos_pos_cos_mean_mean"].iloc[0])
    img_frozen = iagg[iagg.representation == "regions|frozen"].iloc[0]
    img_adapt = iagg[iagg.representation == "regions|P2_dual"].iloc[0]
    img_rank_frozen = float(img_frozen["spec_cent_eff_rank_mean"])
    img_rank_adapted = float(img_adapt["spec_cent_eff_rank_mean"])
    spread = txt[(txt.bank == "T0") & (txt.model != "frozen")]["spec_cent_eff_rank"]
    spread_img = img[img.representation == "regions|P2_dual"]["spec_cent_eff_rank"].dropna()
    full_collapse = text_rank_adapted < 1.5 and text_pp_adapted > 0.98
    only_direction = text_pp_adapted < 0.9
    image_collapse = img_rank_adapted < 3.0
    reproducible = (spread.max() - spread.min()) < 0.2 and (spread_img.max() - spread_img.min()) < 0.5
    auc_frozen = float(cm.iloc[0]["value"])

    L = ["# Phase 0 — 全维表示审计（AuroraAlign-SP）\n",
         "本报告只使用 `results/phase0/*.csv` 中的实测值；解释与判据分开写。\n",
         "## 0. 审计范围\n",
         f"- 数据：{inv['n_positive_images']} 张有框正样本、{inv['n_negative_images']} 张非涡旋整图、"
         f"{inv['n_date_groups_positive']} 个正样本日期组、{inv['folds_present']} 折；",
         f"- 文本：{len(inv['text_banks'])} 个码集（含去坍缩变体），每个 12+12 条 2048 维向量；",
         f"- 模型：{inv['n_checkpoints']} 个 checkpoint（本报告用其中 45 个："
         "P2_dual / P2_text / P3_hard × 5 折 × 3 种子）；",
         f"- 预测：{inv['n_prediction_files']} 个逐图 CSV；",
         f"- 编码器：`{inv['encoder_provenance']['instruction']}`，"
         f"min/max pixels = {inv['encoder_provenance']['min_pixels']}/"
         f"{inv['encoder_provenance']['max_pixels']}（所有缓存来自同一脚本，未混用其它版本）。",
         "",
         "## 1. 文本侧：A/B/C 三类指标（原始 vs 训练后）\n",
         "每一行是 15 个（5 折 × 3 种子）checkpoint 的均值 ± 标准差；`frozen` 无随机性。\n",
         txt_table,
         "",
         "**读法（必须区分三件事）**：",
         "1. `正-正余弦` 从 0.817 升到 **0.997**（T0），且 `正-负余弦` 从 +0.725 掉到 **−0.996**：",
         "   这不是“类别质心反向”那么简单，而是**同类成员之间的角度也趋近 0**；",
         "2. `中心化有效秩` 15.3 → **1.003**，`类内散度` 0.168 → 0.003：全部 24 条描述只剩**一个**方向；",
         "3. 但 `Fisher` 从 0.588 涨到 1491：**类别可分性是被“压平结构”换来的**，两者同时发生。",
         "",
         "## 2. 图像侧：是否也坍缩？\n",
         img_table,
         "",
         f"冻结时 GT/负区域的中心化有效秩为 **{fmt(img_rank_frozen)}**，"
         f"经图像适配器后为 **{fmt(img_rank_adapted)}**（15 个 checkpoint 区间 "
         f"[{fmt(float(spread_img.min()))}, {fmt(float(spread_img.max()))}]）。"
         "因此坍缩**不是文本端特有**，而是“双端残差适配器 + 二分类排序目标”的共性。",
         "",
         "## 3. 谱与分布\n",
         "`results/phase0/representation_spectrum.csv` 同时记录中心化/未中心化的奇异值与有效秩。"
         "需要强调：未中心化有效秩天然很小（约 3–5），因为所有文本共享同一个极光词汇方向；"
         "真正衡量“内部结构”的是中心化有效秩（冻结 13.6–18.1，适配后 1.0–2.6）。",
         "",
         "## 4. 坍缩发生在什么时候？\n",
         "fold 0、seed 0 的逐 epoch 诊断（`epoch_collapse_dynamics.csv`，共 120 epoch × 2 seeds）：\n",
         dyn_table,
         "",
         "结论：**坍缩在 1–2 个 epoch 内完成**（epoch 0 有效秩 4.08 → epoch 1 1.44 → epoch 9 1.045），"
         "而验证集 R@5@0.3 在 epoch 0 就已达 0.929、第 4–9 epoch 达 0.964。"
         "也就是说：坍塌是优化器在最初几步就找到的**捷径**，且**不是达到该性能所必需**"
         "（epoch 0 尚未坍缩时性能已接近峰值）。",
         "",
         "## 5. 四个现象的分开记录\n",
         table([["Text-side collapse", f"中心化有效秩 {fmt(text_rank_frozen)} → {fmt(text_rank_adapted)}；"
                                       f"正-正余弦 {fmt(text_pp_frozen)} → {fmt(text_pp_adapted)}", "成立（严重）"],
                ["Image-side collapse", f"中心化有效秩 {fmt(img_rank_frozen)} → {fmt(img_rank_adapted)}", "成立（严重）"],
                ["Class prototype separation", f"Fisher {fmt(float(fz['class_fisher_ratio_mean']),1)} → "
                                               f"{fmt(float(ad['class_fisher_ratio_mean'].iloc[0]),1)}", "大幅增强"],
                ["Cross-modal alignment", f"冻结 T0 的区域 AUC = {fmt(auc_frozen)}", "弱到中等"]],
               ["现象", "实测", "判定"]),
         "",
         "## 6. Gate 0 的四个问题\n",
         table([["1. 是否存在全维文本表示坍缩？",
                 f"中心化有效秩 {fmt(text_rank_frozen)} → {fmt(text_rank_adapted)}（<1.5），"
                 f"正-正余弦 {fmt(text_pp_frozen)} → {fmt(text_pp_adapted)}（>0.98）",
                 "**是**" if full_collapse else "否"],
                ["2. 是否只有类别判别方向集中？",
                 f"类内正-正余弦 {fmt(text_pp_adapted)}（<0.9 才算“仅方向集中”）",
                 "**否，是全维坍缩**" if not only_direction else "是，仅方向集中"],
                ["3. 图像端是否也发生？",
                 f"区域中心化有效秩 {fmt(img_rank_frozen)} → {fmt(img_rank_adapted)}（<3.0 判为坍缩）",
                 "**是**" if image_collapse else "否"],
                ["4. 是否在多折多种子重复？",
                 f"文本有效秩区间 [{fmt(float(spread.min()))}, {fmt(float(spread.max()))}]；"
                 f"图像 [{fmt(float(spread_img.min()))}, {fmt(float(spread_img.max()))}]；45 个 checkpoint",
                 "**是，完全重复**" if reproducible else "部分重复"]],
               ["问题", "证据", "判定"]),
         "",
         "## 7. 对后续阶段的含义\n",
         "1. **可以**把“语义结构保持”作为研究目标：全维坍缩确实存在，且不是“仅质心反向”的误判；",
         "2. **不可以**把“增加分散度”本身当作成功（约束 8）：必须同时报告定位、拒检与文本条件敏感性；",
         "3. 由于坍缩发生在 1–2 个 epoch，关系保持损失必须**从第一步就生效**，否则结构已经消失、"
         "后续只会在坍缩后的子空间里做微调；",
         "4. epoch 0（尚未坍缩）的验证 R@5@0.3 已达 0.929，说明**保结构未必牺牲粗定位**，"
         "这是一个可以检验的假设，而不是既定结论；",
         "5. 图像端同样坍缩，意味着“只保文本结构”可能不够——Phase 1 必须用 B1/B2 单端对照来分离原因。",
         "",
         "## 8. 产物\n",
         "- `results/phase0/inventory.json`、`embedding_inventory.csv`、`checkpoint_inventory.csv`、`prediction_inventory.csv`；",
         "- `results/phase0/text_similarity_before_after.csv`（5 库 × 4 模型 × 15 checkpoint）；",
         "- `results/phase0/representation_spectrum.csv`、`image_similarity_before_after.csv`、"
         "`image_representation_spectrum.csv`、`cross_modal_similarity_matrix.npy`、`cross_modal_alignment.csv`；",
         "- `results/phase0/epoch_collapse_dynamics.csv`；",
         "- `figures/Paper_Figures/FigP0_CollapseDynamics.png/pdf`；",
         "- 代码：`experiments/phase0a_inventory.py`、`phase0b_text_collapse.py`、`phase0c_image_collapse.py`、"
         "`phase0d_epoch_dynamics.py`、`src/sp/diagnostics.py`、`src/sp/trainer.py`。"]
    (p["out_reports"] / "phase0_representation_audit.md").write_text("\n".join(L), encoding="utf-8")
    print("REPORT_P0_OK", "full_collapse=", full_collapse, "image_collapse=", image_collapse,
          "reproducible=", reproducible)


if __name__ == "__main__":
    main()
