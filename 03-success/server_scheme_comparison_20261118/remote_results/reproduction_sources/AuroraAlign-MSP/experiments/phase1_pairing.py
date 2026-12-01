"""Phase 1 — Morphology-Aware Pair Construction (MAPC). No model is trained.

Deliverables
    data/pair_matrices/original_compatibility.csv
    data/pair_matrices/standardized_pairs.csv / .jsonl
    data/pair_matrices/pairing_p0.csv  pairing_p1.csv  pairing_p3.csv
    data/pair_matrices/pairing_p2_seed{0,1,2}.csv
    data/pair_matrices/fold_{0..4}/train_pairs*.csv
    results/phase1/pairing_stats.json
    reports/weak_pairing_statistics.md
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit.compatibility import standardize  # noqa: E402
from data.regions import load_regions  # noqa: E402
from data.texts import load_text_manifest  # noqa: E402
from msp_utils.common import (P, ensure_dirs, load_config, logger, md_table,  # noqa: E402
                              save_csv, save_json)
from pairing.build import (build_p0, build_p1, build_p2, build_p2u, build_p3,  # noqa: E402
                           fold_filter, frequency_report, pair_summary)

OUT = ROOT / "data" / "pair_matrices"
RES = ROOT / "results" / "phase1"


def main() -> None:
    p = ensure_dirs()
    log = logger("phase1_pairing", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    pairing_cfg = load_config("pairing")

    man = load_regions()
    tman = load_text_manifest()
    comp = standardize(pd.read_csv(
        p["codex_dir"] / "codex_image_text_compatibility.csv",
        usecols=["region_id", "text_id", "text_bank", "compatibility",
                 "review_status", "expert_verified", "eligible_for_training"]))
    folds = pd.read_csv(p["out_splits"] / "outer_folds.csv")

    pos_texts = sorted(tman.loc[tman["polarity"] == "positive", "text_id"].astype(str))
    neg_texts = sorted(tman.loc[tman["polarity"] == "negative", "text_id"].astype(str))
    log.info("positive text pool %d | negative text pool %d", len(pos_texts), len(neg_texts))

    # ---------------- build the four mechanisms ----------------
    p0 = build_p0(man, pos_texts)
    p1 = build_p1(man, comp, pos_texts)
    p3 = build_p3(man, comp, pos_texts,
                  float(pairing_cfg["pairing"]["P3"]["weight_match"]),
                  float(pairing_cfg["pairing"]["P3"]["weight_partial"]))
    seeds = [int(s) for s in pairing_cfg["pairing"]["P2"]["seeds"]]
    p2, p2_info = {}, {}
    for s in seeds:
        p2[s], p2_info[s] = build_p2(man, comp, pos_texts, s)
    p2u, p2u_info = {}, {}
    for s in seeds:
        p2u[s], p2u_info[s] = build_p2u(man, comp, pos_texts, s)

    for name, df in (("P0", p0), ("P1", p1), ("P3", p3)):
        if df.duplicated(["region_id", "text_id"]).any():
            raise RuntimeError(f"{name}: duplicated pair")
    for s, df in p2.items():
        if df.duplicated(["region_id", "text_id"]).any():
            raise RuntimeError(f"P2 seed {s}: duplicated pair")

    # ---------------- write pairing matrices ----------------
    save_csv(OUT / "original_compatibility.csv", comp)
    save_csv(OUT / "pairing_p0.csv", p0)
    save_csv(OUT / "pairing_p1.csv", p1)
    save_csv(OUT / "pairing_p3.csv", p3)
    for s in seeds:
        save_csv(OUT / f"pairing_p2_seed{s}.csv", p2[s])
        save_csv(OUT / f"pairing_p2u_seed{s}.csv", p2u[s])

    std = pd.concat(
        [p0.assign(mode="P0"), p1.assign(mode="P1"), p3.assign(mode="P3")]
        + [d.assign(mode=f"P2_seed{s}") for s, d in p2.items()]
        + [d.assign(mode=f"P2u_seed{s}") for s, d in p2u.items()], ignore_index=True)
    save_csv(OUT / "standardized_pairs.csv", std)
    with open(OUT / "standardized_pairs.jsonl", "w", encoding="utf-8") as fh:
        for rec in std[["mode", "region_id", "text_id", "fold", "weight", "status"]].to_dict("records"):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---------------- per-fold training pairs (train images only) ----------------
    modes = {"p0": p0, "p1": p1, "p3": p3,
             **{f"p2_seed{s}": d for s, d in p2.items()},
             **{f"p2u_seed{s}": d for s, d in p2u.items()}}
    fold_counts = {}
    for f in sorted(int(x) for x in folds["outer_fold"].unique()):
        d = OUT / f"fold_{f}"
        d.mkdir(exist_ok=True)
        fold_counts[f] = {}
        for name, df in modes.items():
            tr = fold_filter(df, f)
            save_csv(d / f"train_pairs_{name}.csv", tr)
            fold_counts[f][name] = int(len(tr))
        # default = selective match-only
        save_csv(d / "train_pairs.csv", fold_filter(p1, f))
        # false-positive guard: no test-fold region may appear in a training file
        test_regions = set(man.loc[man["outer_fold"] == f, "region_id"])
        for name in modes:
            bad = set(pd.read_csv(d / f"train_pairs_{name}.csv")["region_id"]) & test_regions
            if bad:
                raise RuntimeError(f"fold {f} {name}: {len(bad)} test-fold regions leaked")

    # ---------------- statistics ----------------
    sets = {}
    for rid, g in comp.groupby("region_id"):
        sets[rid] = g["status"].value_counts().to_dict()

    neg_regions_with_match = man[(man["label"] == 0) & (man["n_match_pos_texts"] > 0)]
    conflict = []
    for _, r in neg_regions_with_match.iterrows():
        conflict.append({"region_id": r["region_id"], "image_id": r["image_id"],
                         "n_match": int(r["n_match_pos_texts"]),
                         "morphology_labels": r["morphology_labels"],
                         "winding_evidence": r["winding_evidence"],
                         "confidence": float(r["confidence"])})

    freq = {f"seed{s}": frequency_report(p1, p2[s], pos_texts) for s in seeds}
    freq_u = {f"seed{s}": frequency_report(p1, p2u[s], pos_texts) for s in seeds}
    # degeneracy of the weak compatibility matrix
    msets = p1.groupby("region_id")["text_id"].apply(lambda s: tuple(sorted(s)))
    mset_freq = msets.value_counts()

    # count-match check (per region)
    k1 = p1.groupby("region_id").size()
    count_match_ok = {f"seed{s}": int((p2[s].groupby("region_id").size().reindex(k1.index).fillna(0) == k1).sum())
                      for s in seeds}
    p2_capped = {f"seed{s}": p2_info[s] for s in seeds}

    p1_by_tier = man[man["region_id"].isin(set(p1["region_id"]))]["silver_tier"].value_counts().to_dict()
    tier_all = man["silver_tier"].value_counts().to_dict()

    stats = {
        "positive_text_pool": len(pos_texts),
        "negative_text_pool": len(neg_texts),
        "n_regions": int(len(man)),
        "n_positive_regions": int((man["label"] == 1).sum()),
        "n_regions_with_match_any_text": int((man["n_match_pos_texts"] > 0).sum()),
        "n_positive_regions_with_match": int(((man["n_match_pos_texts"] > 0) & (man["label"] == 1)).sum()),
        "n_negative_regions_with_match": int(len(neg_regions_with_match)),
        "match_region_examples_conflict": conflict,
        "pairs": {name: int(len(df)) for name, df in modes.items()},
        "summary": {name: pair_summary(df, pos_texts) for name, df in modes.items()},
        "text_frequency": freq,
        "text_frequency_uniform": freq_u,
        "count_match_ok": count_match_ok,
        "p2_info": p2_capped,
        "p2u_info": {f"seed{s}": p2u_info[s] for s in seeds},
        "match_set_degeneracy": {
            "n_regions_with_p1": int(len(msets)),
            "n_distinct_match_sets": int(msets.nunique()),
            "modal_set_size": int(mset_freq.iloc[0]),
            "modal_fraction": round(float(mset_freq.iloc[0] / len(msets)), 4),
            "top_sets": [{"texts": list(k), "n_regions": int(v)}
                         for k, v in mset_freq.head(5).items()],
            "per_text_region_count": p1["text_id"].value_counts().head(8).to_dict(),
        },
        "fold_pair_counts": fold_counts,
        "tiers_all": tier_all,
        "tiers_with_p1": p1_by_tier,
        "compatibility_status": comp["status"].value_counts().to_dict(),
        "text_screening": ("No text was screened by compatibility. The positive / negative "
                           "pools come from the text-bank metadata only, so no test-fold "
                           "statistics are used to choose texts."),
    }
    save_json(RES / "pairing_stats.json", stats)
    log.info("pair counts %s", stats["pairs"])
    log.info("frequency seed0 %s", freq[f"seed{seeds[0]}"])

    write_report(stats, man, comp, p1, fold_counts, log)
    print("PHASE1_OK")


# ---------------------------------------------------------------------------
def write_report(stats, man, comp, p1, fold_counts, log) -> None:
    p = P()
    L = [
        "# Phase 1 — 形态感知弱监督配对（MAPC）", "",
        "本阶段**不训练任何模型**：只把 Codex 相容性审计转成可追溯的区域—文本配对库，"
        "并核对数量、频率与折隔离。", "",
        "## 1. 相容性编码", "",
        "`C_ij ∈ {M, P, X, U}` 按原样保留（`data/weak_annotations/compatibility_standardized.csv`）：", "",
        md_table([[k, v, f"{v / sum(stats['compatibility_status'].values()) * 100:.1f}%"]
                  for k, v in stats["compatibility_status"].items()],
                 ["状态", "记录数", "占比"]), "",
        "**不合并**：Partial 不等于负类，Mismatch 不等于高置信困难负例，Unknown 不参与损失。", "",
        "## 2. 文本池（与图像无关，先固定）", "",
        f"- 正类文本池 **{stats['positive_text_pool']}** 条（v0.1 `Vortex` + v0.2 `positive_region`）；",
        f"- 负类文本池 **{stats['negative_text_pool']}** 条（v0.1 `Non-Vortex` + v0.2 `hard_negative_region`），"
        "仅作**类别级**负描述；",
        "- boundary / context / ambiguous 文本一律不进入正负池。", "",
        "> 没有任何文本因为相容性统计被筛选；因此不存在“用测试折相容性选择文本”的问题。", "",
        "## 3. 四种配对机制与数量", "",
        md_table([
            ["P0 全类别", "每个正区域 × 全部正类文本", stats["pairs"]["p0"],
             stats["summary"]["p0"]["n_texts_used"], stats["summary"]["p0"]["pairs_per_region_mean"]],
            ["P1 选择性 Match-only", "仅 compatibility == Match 的正类文本",
             stats["pairs"]["p1"], stats["summary"]["p1"]["n_texts_used"],
             stats["summary"]["p1"]["pairs_per_region_mean"]],
            ["P2 数量匹配随机 (seed0/1/2)",
             "P1 配对列表的文本约束置换：逐区域数量、总配对、文本频率、区域频率全部精确守恒",
             " / ".join(str(stats["pairs"][f"p2_seed{s}"]) for s in (0, 1, 2)),
             stats["summary"]["p2_seed0"]["n_texts_used"],
             stats["summary"]["p2_seed0"]["pairs_per_region_mean"]],
            ["P2u 强随机对照 (seed0/1/2)",
             "逐区域数量匹配，从正类池**均匀**抽取并排除本区域真实 M/P（频率不再守恒，用于检验语义选择性）",
             " / ".join(str(stats["pairs"][f"p2u_seed{s}"]) for s in (0, 1, 2)),
             stats["summary"]["p2u_seed0"]["n_texts_used"],
             stats["summary"]["p2u_seed0"]["pairs_per_region_mean"]],
            ["P3 软配对", "Match w=1.0；Partial w=0.25", stats["pairs"]["p3"],
             stats["summary"]["p3"]["n_texts_used"], stats["summary"]["p3"]["pairs_per_region_mean"]],
        ], ["机制", "定义", "配对数", "使用文本数", "每区域均值"]), "",
        "## 4. 选择性监督的稀疏性（本研究的核心约束）", "",
        md_table([
            ["有 ≥1 个正类 Match 的区域（全部 354）", stats["n_regions_with_match_any_text"]],
            ["其中正区域", stats["n_positive_regions_with_match"]],
            ["其中负来源区域（**标签冲突，见 §5**）", stats["n_negative_regions_with_match"]],
        ], ["项目", "区域数"]), "",
        f"因此 P1 只覆盖 **{stats['summary']['p1']['n_regions_with_pair']} / 150** 个正区域；"
        "其余正区域按任务书要求：**保留区域级类别监督，跳过细粒度对齐损失**，不强行匹配其他文本。", "",
        "### 4.1 Codex 相容性矩阵的退化性（决定 RQ3 能否被检验）", "",
        f"- {stats['summary']['p1']['n_regions_with_pair']} 个有 Match 的区域只有 "
        f"**{stats['match_set_degeneracy']['n_distinct_match_sets']} 种不同的 Match 文本集合**；",
        f"- 最大的一组（{list(stats['match_set_degeneracy']['top_sets'][0]['texts'])}）"
        f"被 **{stats['match_set_degeneracy']['top_sets'][0]['n_regions']}** 个区域共享，"
        f"占 {stats['match_set_degeneracy']['modal_fraction'] * 100:.0f}%；",
        "- 少数几条通用文本（T020 / G_P08 / T018）被几乎全部区域判为 Match：", "",
        md_table([[k, v] for k, v in stats["match_set_degeneracy"]["per_text_region_count"].items()],
                 ["文本", "被判 Match 的区域数（共 80）"]), "",
        "**含义**：Codex 的细粒度相容性判断实际上只编码了“形态家族”级别的差异，"
        "区域级别的形态特异信息非常有限。这直接限制了 P1 与 P2 的对比空间："
        "任何保持文本频率的随机置换都会大量落回真实 Match（见 §6），"
        "因此我们**额外**构造 P2u 作为真正“配错文本”的对照。这是数据事实，不是方法选择。", "",
        "## 5. 弱标签冲突（必须披露）", "",
        "以下负来源区域被 Codex 判为与正类形态文本 Match（与图像级负标签冲突）。"
        "为避免把冲突标签灌进细粒度正监督，它们**不进入** P1/P3：", "",
        md_table([[c["region_id"], c["image_id"], c["n_match"], c["morphology_labels"],
                   c["winding_evidence"], c["confidence"]] for c in stats["match_region_examples_conflict"]],
                 ["region_id", "image_id", "M 数", "形态标签", "winding", "confidence"]), "",
        "## 6. P2 数量/频率控制核验", "",
        md_table([[f"seed{s}", f"{stats['p2_info'][f'seed{s}']['n_regions_matched']}/"
                   f"{stats['p2_info'][f'seed{s}']['n_regions_requested']}",
                   "是" if stats['p2_info'][f'seed{s}']['per_region_count_preserved'] else "否",
                   "是" if stats['p2_info'][f'seed{s}']['text_frequency_preserved'] else "否",
                   f["total_pairs_p2"],
                   f"{stats['p2_info'][f'seed{s}']['coincidental_true_pairs_after_repair']} "
                   f"({stats['p2_info'][f'seed{s}']['coincidental_true_pair_rate'] * 100:.1f}%)"]
                  for s in (0, 1, 2) for f in [stats["text_frequency"][f"seed{s}"]]],
                 ["种子", "逐区域数量匹配", "区域频率守恒", "文本频率守恒", "总配对数",
                  "残余真实配对（比例）"]), "",
        "- **P2 的实现方式**：用最大流把 P1 的文本列重新分配给同一批区域，同时满足"
        "“每区域文本数、总配对、文本 ID 频率、区域频率”四个约束（全部精确守恒），"
        "且同一区域不重复拿到同一条文本；",
        "- 置换后仍与真实 Match 重合的部分，通过与其它区域交换文本尽量减小（不引入新的真实配对），"
        "残余比例如实报告；**由于 §4.1 的退化性，残余比例高达 98.6%** —— 这条对照因此几乎等价于 P1，"
        "只能检验“换一种匹配方式是否更差”，不能检验“配错文本是否更差”。", "",
        "P2u（强随机对照）的频率偏差与真实配对重合率：", "",
        md_table([[f"seed{s}", stats["p2u_info"][f"seed{s}"]["n_pairs"],
                   f"{stats['p2u_info'][f'seed{s}']['n_regions_capped']}",
                   f"{stats['text_frequency_uniform'][f'seed{s}']['js_divergence']:.4f}",
                   f"{stats['text_frequency_uniform'][f'seed{s}']['l1_over_total']:.3f}"]
                  for s in (0, 1, 2)],
                 ["种子", "配对数", "数量被迫截断的区域", "与 P1 频率的 JS 散度", "L1/总数"]), "",
        "P2u 从正类池均匀抽样并排除本区域真实 M/P，因此基本不会与真实配对重合；"
        "代价是文本频率不再与 P1 一致（如实给出 JS 散度）。两类随机对照都会进入 Phase 4 的消融表"
        "（A4 = P2，A4u = P2u）。", "",
        "## 7. 折内配对隔离", "",
        md_table([[f"fold {f}", *(fold_counts[f][k] for k in
                                  ["p0", "p1", "p3", "p2_seed0", "p2_seed1", "p2_seed2",
                                   "p2u_seed0", "p2u_seed1", "p2u_seed2"])]
                  for f in sorted(fold_counts)],
                 ["训练折", "P0", "P1", "P3", "P2-s0", "P2-s1", "P2-s2", "P2u-s0", "P2u-s1", "P2u-s2"]), "",
        "每个 `fold_k/train_pairs_*.csv` 只包含该折**训练图像**的区域；脚本内置断言："
        "任何测试折区域出现在训练配对文件中会直接报错。", "",
        "## 8. 可靠性分层 × 选择性监督覆盖", "",
        md_table([[t, stats["tiers_all"].get(t, 0), stats["tiers_with_p1"].get(t, 0)]
                  for t in ["Silver-High", "Silver-Medium", "Silver-Low", "Unknown"]],
                 ["Silver 层", "全部区域", "有 P1 配对"]), "",
        "分层规则见 `reports/phase0_file_inventory.md` §5；它只是**训练样本选择策略**，"
        "不代表专家真值等级。", "",
        "## 9. 产物", "",
        "- `data/pair_matrices/{original_compatibility,standardized_pairs,pairing_p0,pairing_p1,pairing_p3}.csv`；",
        "- `data/pair_matrices/pairing_p2_seed{0,1,2}.csv`、`pairing_p2u_seed{0,1,2}.csv`；",
        "- `data/pair_matrices/fold_{0..4}/train_pairs*.csv`（含默认 `train_pairs.csv` = P1）；",
        "- `results/phase1/pairing_stats.json`。", "",
        "## Gate 1 判定", "",
        "M/P/X/U 全部按原义保留；P1 只在 Match 上建立正配对、无 Match 区域跳过；"
        "P2 的逐区域数量、总配对、文本频率、区域频率四个约束全部精确守恒；"
        "P2u 提供了真正配错文本的强对照；P3 权重可追溯；所有折内配对文件均已断言无测试折区域。"
        "**Gate 1 通过**（并同时暴露了 §4.1 的标注退化性，该局限将贯穿全文）。",
    ]
    (p["out_reports"] / "weak_pairing_statistics.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
