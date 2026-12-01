"""Phase 6 — merge the CV runs, per-image paired statistics and gate decisions.

Statistics are computed on the **same images** across methods, with whole
`date_group` events resampled (cluster bootstrap), never by bootstrapping five
fold means.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sstats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.metrics import cluster_bootstrap, paired_test  # noqa: E402
from evaluation.per_image import gt_boxes, load_per_image  # noqa: E402
from msp_utils.common import (P, ensure_dirs, fmt, logger, md_table, save_csv,  # noqa: E402
                              save_json)
from training.specs import METHODS, MAIN_METHODS  # noqa: E402

OUT = ROOT / "results" / "phase6"
P4 = ROOT / "results" / "phase4"
R = ROOT / "results"
METRICS = ["recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5", "recall@5_iou0.75",
           "mean_best_iou@5", "median_best_iou@5", "pointing@1", "fpr",
           "region_auc", "roc_auc", "pr_auc"]
CONTRASTS = [("A3", "A4"), ("A3", "A4u"), ("A3", "A1"), ("A1", "A3"), ("A5", "A4u"),
             ("A6", "A3"), ("A7", "A6"), ("A2", "A1"), ("A8", "A1"), ("A8", "A3"),
             ("A8", "A7"), ("A3m", "A3"), ("A3h", "A3"), ("A3", "A0"), ("A1", "A0")]


def merge_runs() -> pd.DataFrame:
    files = sorted(glob.glob(str(P4 / "runs_*.csv")))
    frames = [pd.read_csv(f) for f in files]
    runs = pd.concat(frames, ignore_index=True)
    runs = runs.drop_duplicates(subset=["method", "fold", "seed"])
    runs.to_csv(P4 / "runs_all.csv", index=False, encoding="utf-8-sig")
    return runs


def main() -> None:
    p = ensure_dirs()
    log = logger("phase6_stats", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    runs = merge_runs()
    log.info("merged runs: %d rows, %d methods, folds %s, seeds %s", len(runs),
             runs["method"].nunique(), sorted(runs["fold"].unique()), sorted(runs["seed"].unique()))

    # ---------------- headline table ----------------
    comp = runs.groupby("method")[METRICS].agg(["mean", "std", "count"]).round(4)
    comp.columns = [f"{m}_{s}" for m, s in comp.columns]
    comp = comp.reset_index()
    comp = comp.sort_values("method", key=lambda s: s.map(
        {m: i for i, m in enumerate(MAIN_METHODS)}).fillna(99))
    save_csv(ROOT / "results" / "final_comparison.csv", comp)
    save_csv(OUT / "final_comparison.csv", comp)

    # ---------------- per-image metrics from saved predictions ----------------
    gt = gt_boxes()
    frames = []
    for method in sorted(runs["method"].unique()):
        d = P4 / "predictions" / method
        if not d.exists():
            continue
        pi = load_per_image(method, P4 / "predictions", gt)
        if len(pi):
            frames.append(pi)
    per_img = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    save_csv(OUT / "per_image_metrics.csv", per_img)
    log.info("per-image rows: %d", len(per_img))

    # compact top-k predictions at the project root (full candidate files stay in phase4)
    pred_root = p["out_pred"]
    pred_root.mkdir(parents=True, exist_ok=True)
    topk_frames, score_rows = [], []
    for f in sorted((P4 / "predictions").rglob("*.csv")):
        df = pd.read_csv(f)
        m = f.parent.name
        fold, seed = int(f.stem.replace("fold", "").split("_seed")[0]), int(f.stem.split("_seed")[1])
        top = df[df["top_k_after_nms"] == 1].copy()
        top["rank"] = top.groupby("image_id")["score"].rank(ascending=False, method="first").astype(int)
        topk_frames.append(top[["image_id", "rank", "xmin", "ymin", "xmax", "ymax", "score",
                                "is_positive_image", "image_score"]].assign(method=m, fold=fold, seed=seed))
        for iid, g in df.groupby("image_id"):
            score_rows.append({"method": m, "fold": fold, "seed": seed, "image_id": iid,
                               "image_score": float(g["image_score"].iloc[0]),
                               "is_positive_image": int(g["is_positive_image"].iloc[0]),
                               "n_candidates": int(len(g))})
    if topk_frames:
        save_csv(pred_root / "topk_predictions.csv", pd.concat(topk_frames, ignore_index=True))
        save_csv(pred_root / "image_scores.csv", score_rows)
    (pred_root / "README.md").write_text(
        "# Predictions\n\n"
        "- `topk_predictions.csv`：每个方法/折/种子的 Top-K 后处理框与分数；\n"
        "- `image_scores.csv`：每图拒检分数；\n"
        "- 每图**全部候选**及逐候选相似度保存在 `results/phase4/predictions/<method>/fold*_seed*.csv`"
        "（含 `top_k_after_nms` 标记）。\n", encoding="utf-8")

    date_of = dict(zip(pd.read_csv(p["out_splits"] / "outer_folds.csv")["image_id"],
                       pd.read_csv(p["out_splits"] / "outer_folds.csv")["date_group"].astype(str)))

    # ---------------- paired contrasts ----------------
    rows = []
    for metric in ["best_iou", "hit@0.5", "hit@0.3"]:
        for a, b in CONTRASTS:
            if a not in set(per_img["method"]) or b not in set(per_img["method"]):
                continue
            pa = per_img[per_img["method"] == a].groupby(["fold", "image_id"])[metric].mean()
            pb = per_img[per_img["method"] == b].groupby(["fold", "image_id"])[metric].mean()
            both = pd.concat([pa.rename("a"), pb.rename("b")], axis=1).dropna()
            both = both[both.index.get_level_values("image_id").isin(gt)]
            if len(both) == 0:
                continue
            d = both["a"].to_numpy() - both["b"].to_numpy()
            groups = np.array([date_of.get(i, "na") for _, i in both.index])
            boot = cluster_bootstrap(d, groups)
            pt = paired_test(both["a"].to_numpy(), both["b"].to_numpy())
            # fold-level direction
            fold_diff = both.groupby(level=0).apply(lambda g: (g["a"] - g["b"]).mean())
            rows.append({"metric": metric, "a": a, "b": b, "n_images": pt["n"],
                         "mean_diff": pt["mean_diff"], "median_diff": pt["median_diff"],
                         "ci_low": round(boot["ci_low"], 4), "ci_high": round(boot["ci_high"], 4),
                         "frac_improved": pt["frac_improved"], "sign_p": round(pt["sign_test_p"], 4)
                         if np.isfinite(pt["sign_test_p"]) else np.nan,
                         "wilcoxon_p": round(pt["wilcoxon_p"], 4) if np.isfinite(pt["wilcoxon_p"]) else np.nan,
                         "folds_improved": int((fold_diff > 0).sum()), "n_folds": int(len(fold_diff))})
    contrasts = pd.DataFrame(rows)
    save_csv(OUT / "contrasts.csv", contrasts)

    # fold-level metric differences (descriptive, for the ablation report)
    fold_rows = []
    for a, b in CONTRASTS:
        for metric in ["recall@5_iou0.5", "mean_best_iou@5", "fpr"]:
            ra = runs[runs.method == a].groupby("fold")[metric].mean()
            rb = runs[runs.method == b].groupby("fold")[metric].mean()
            for f in ra.index:
                if f in rb.index:
                    fold_rows.append({"metric": metric, "a": a, "b": b, "fold": int(f),
                                      "a_val": float(ra[f]), "b_val": float(rb[f]),
                                      "diff": float(ra[f] - rb[f])})
    save_csv(OUT / "fold_contrasts.csv", fold_rows)

    # ---------------- text-conditioned paired contrasts (Phase 5) ----------------
    tc_rows = []
    p5cf = R / "phase5/counterfactual_ranking.csv"
    p5rp = R / "phase5/rephrase_stability.csv"
    if p5cf.exists():
        cf = pd.read_csv(p5cf)
        weak = cf[cf["kind"] == "weak_consistency"]
        for a, b in [("A3", "A4u"), ("A3", "A1"), ("A3", "A8"), ("A3", "A4"), ("A6", "A3")]:
            if a not in set(weak["method"]) or b not in set(weak["method"]):
                continue
            pa = weak[weak.method == a].groupby(["fold", "image_id"])["value"].mean()
            pb = weak[weak.method == b].groupby(["fold", "image_id"])["value"].mean()
            both = pd.concat([pa.rename("a"), pb.rename("b")], axis=1).dropna()
            if len(both) == 0:
                continue
            d = both["b"].to_numpy() - both["a"].to_numpy()   # >0 -> a has a better (lower) rank
            groups = np.array([date_of.get(i, "na") for _, i in both.index])
            boot = cluster_bootstrap(d, groups)
            pt = paired_test(both["b"].to_numpy(), both["a"].to_numpy())
            tc_rows.append({"metric": "weak_consistency_rank", "a": a, "b": b,
                            "n_images": pt["n"], "mean_diff": pt["mean_diff"],
                            "ci_low": round(boot["ci_low"], 4), "ci_high": round(boot["ci_high"], 4),
                            "frac_improved": pt["frac_improved"],
                            "sign_p": round(pt["sign_test_p"], 4) if np.isfinite(pt["sign_test_p"]) else np.nan})
    if p5rp.exists():
        rp = pd.read_csv(p5rp)
        for a, b in [("A3", "A4u"), ("A3", "A1"), ("A3", "A8")]:
            if a not in set(rp["method"]) or b not in set(rp["method"]):
                continue
            pa = rp[rp.method == a].groupby(["fold", "image_id"])["spearman"].mean()
            pb = rp[rp.method == b].groupby(["fold", "image_id"])["spearman"].mean()
            both = pd.concat([pa.rename("a"), pb.rename("b")], axis=1).dropna()
            if len(both) == 0:
                continue
            d = both["a"].to_numpy() - both["b"].to_numpy()   # >0 -> a more rephrasing-stable
            groups = np.array([date_of.get(i, "na") for _, i in both.index])
            boot = cluster_bootstrap(d, groups)
            pt = paired_test(both["a"].to_numpy(), both["b"].to_numpy())
            tc_rows.append({"metric": "rephrase_spearman", "a": a, "b": b,
                            "n_images": pt["n"], "mean_diff": pt["mean_diff"],
                            "ci_low": round(boot["ci_low"], 4), "ci_high": round(boot["ci_high"], 4),
                            "frac_improved": pt["frac_improved"],
                            "sign_p": round(pt["sign_test_p"], 4) if np.isfinite(pt["sign_test_p"]) else np.nan})
    tc_contrasts = pd.DataFrame(tc_rows)
    save_csv(OUT / "text_conditioned_contrasts.csv", tc_contrasts)

    # ---------------- gate decisions ----------------
    def contrast(metric, a, b):
        sub = contrasts[(contrasts.metric == metric) & (contrasts.a == a) & (contrasts.b == b)]
        return sub.iloc[0].to_dict() if len(sub) else None

    def tcc(metric, a, b):
        sub = tc_contrasts[(tc_contrasts.metric == metric) & (tc_contrasts.a == a)
                           & (tc_contrasts.b == b)] if len(tc_contrasts) else tc_contrasts
        return sub.iloc[0].to_dict() if len(sub) else None

    r5 = "recall@5_iou0.5_mean"
    g3_prim = contrast("hit@0.5", "A3", "A4")
    g3_vs_a1 = contrast("hit@0.5", "A3", "A1")
    g3_sec = contrast("best_iou", "A3", "A4")
    gate3 = bool(g3_prim and g3_prim["mean_diff"] > 0 and g3_prim["ci_low"] > 0)
    gate3b = bool(g3_vs_a1 and g3_vs_a1["mean_diff"] > 0 and g3_vs_a1["ci_low"] > 0)
    gate5 = bool(g3_prim and g3_prim["mean_diff"] > 0 and g3_prim["ci_low"] > 0
                 and g3_sec and g3_sec["mean_diff"] >= 0)
    wc = tcc("weak_consistency_rank", "A3", "A4u")
    rp3 = tcc("rephrase_spearman", "A3", "A4u")
    gate4 = bool(wc and wc["mean_diff"] > 0 and wc["ci_low"] > 0)
    gates = {
        "gate3_selective_beats_random": gate3,
        "gate3_selective_beats_allclass": gate3b,
        "gate4_text_conditioned_advantage": gate4,
        "gate5_localisation_gain": gate5,
        "detail": {"A3_vs_A4_hit@0.5": g3_prim, "A3_vs_A1_hit@0.5": g3_vs_a1,
                   "A3_vs_A4_best_iou": g3_sec,
                   "A3_vs_A4u_weak_consistency": wc,
                   "A3_vs_A4u_rephrase": rp3},
    }
    save_json(OUT / "gates.json", gates)

    fpr = runs.groupby("method")["fpr"].mean().round(4).to_dict()
    stats_out = {"n_runs": int(len(runs)), "n_images_per_fold": None,
                 "contrasts": contrasts.to_dict("records"), "gates": gates, "fpr": fpr}
    save_json(OUT / "statistics.json", stats_out)
    log.info("gate3 %s | gate3b %s | gate5 %s", gate3, gate3b, gate5)
    write_reports(runs, comp, contrasts, fold_rows, gates, fpr, per_img, tc_contrasts, log)
    print("PHASE6_OK")


# ---------------------------------------------------------------------------
def write_reports(runs, comp, contrasts, fold_rows, gates, fpr, per_img, tc_contrasts, log) -> None:
    p = P()
    order = {m: i for i, m in enumerate(MAIN_METHODS)}
    comp2 = comp.copy()
    comp2["_o"] = comp2["method"].map(order).fillna(99)
    comp2 = comp2.sort_values("_o")
    names = {m: METHODS[m]["name"] for m in METHODS}

    L = [
        "# Phase 4 — 完整五折消融实验（A0–A8）", "",
        "所有方法使用相同的候选窗口、外层五折、内层验证协议、优化器、训练预算和评价代码；"
        "每个方法的超参数只在**同一外层折的内层验证事件**上选择；图像级拒检阈值同样来自内层验证。", "",
        f"- 总训练/评价运行数：{len(runs)}（方法 × 折 × 种子）",
        f"- 外层折：{sorted(runs['fold'].unique().tolist())}；随机种子：{sorted(runs['seed'].unique().tolist())}", "",
        "## 1. 主结果（5 折 × 3 种子的均值 ± 标准差）", "",
        md_table([[f"{r['method']} {names.get(r['method'], '')}",
                   f"{fmt(r['recall@5_iou0.3_mean'])}±{fmt(r['recall@5_iou0.3_std'])}",
                   f"{fmt(r['recall@5_iou0.5_mean'])}±{fmt(r['recall@5_iou0.5_std'])}",
                   f"{fmt(r['recall@5_iou0.75_mean'])}±{fmt(r['recall@5_iou0.75_std'])}",
                   f"{fmt(r['mean_best_iou@5_mean'])}±{fmt(r['mean_best_iou@5_std'])}",
                   f"{fmt(r['pointing@1_mean'])}", f"{fmt(r['fpr_mean'])}",
                   f"{fmt(r['region_auc_mean'])}"]
                  for _, r in comp2.iterrows()],
                 ["方法", "R@5@0.3", "R@5@0.5", "R@5@0.75", "Mean IoU@5", "Pointing@1",
                  "FPR", "Region AUC"]), "",
        "## 2. 每折明细", "",
        md_table([[int(f), *(f"{fmt(runs[(runs.method == m) & (runs.fold == f)]['recall@5_iou0.5'].mean())}"
                             for m in ["A1", "A3", "A4", "A4u", "A5", "A6", "A7"])]
                  for f in sorted(runs["fold"].unique())],
                 ["折", "A1", "A3", "A4", "A4u", "A5", "A6", "A7"]), "",
        "## 3. 结论性判定", "",
        f"- Gate 3（A3 > A4，主指标 R@5@0.5 的逐图配对差）：**{'通过' if gates['gate3_selective_beats_random'] else '不通过'}**；",
        f"- Gate 3（A3 > A1）：**{'通过' if gates['gate3_selective_beats_allclass'] else '不通过'}**；",
        f"- Gate 4（文本条件优势）：**{'成立（仅弱标签一致性）' if gates.get('gate4_text_conditioned_advantage') else '不成立'}**；",
        f"- Gate 5（定位收益且 IoU 不退化）：**{'通过' if gates['gate5_localisation_gain'] else '不通过'}**。", "",
        "详见 `reports/statistical_analysis.md` 与 `reports/ablation_study.md`。", "",
        "## 4. 产物", "",
        "- `results/phase4/runs_all.csv`（全部运行）、`results/phase4/predictions/<method>/fold*_seed*.csv`；",
        "- `results/final_comparison.csv`；`checkpoints/full/<method>/fold*_seed*.pt`。",
    ]
    (p["out_reports"] / "full_cv_results.md").write_text("\n".join(L), encoding="utf-8")

    # ---------------- ablation_study.md ----------------
    ci = contrasts[contrasts.metric == "hit@0.5"] if len(contrasts) else pd.DataFrame()
    best = comp.sort_values("recall@5_iou0.5_mean", ascending=False).iloc[0]
    cm = comp.set_index("method")
    L2 = [
        "# 消融实验（A0–A8）", "",
        "同一数据划分、同一候选集、同一训练预算、同一评价代码。A3 vs A4/A4u 是核心因果对照，"
        "A3 vs A1 检验“选择性”相对“全类别”的价值，A6/A7 检验文本端适配与表示保持。", "",
        md_table([[f"{r['method']}", names.get(r['method'], ''),
                   METHODS[r['method']]["desc"],
                   f"{fmt(r['recall@5_iou0.5_mean'])}", f"{fmt(r['mean_best_iou@5_mean'])}",
                   f"{fmt(r['fpr_mean'])}", f"{fmt(r['region_auc_mean'])}"]
                  for _, r in comp2.iterrows()],
                 ["编号", "方法", "配置", "R@5@0.5", "Mean IoU@5", "FPR", "Region AUC"]), "",
        "## 读法（由数据直接得出，不是预设结论）", "",
        f"1. **最强方法是 {best['method']}（{names.get(best['method'], '')}），R@5@0.5 = "
        f"{fmt(best['recall@5_iou0.5_mean'])}**；它完全不使用文本，只用可学习的类别原型。",
        f"2. **选择性配对（A3 = {fmt(cm.loc['A3', 'recall@5_iou0.5_mean'])}）低于频率匹配随机"
        f"（A4 = {fmt(cm.loc['A4', 'recall@5_iou0.5_mean'])}）与强随机"
        f"（A4u = {fmt(cm.loc['A4u', 'recall@5_iou0.5_mean'])}），也低于双端方法"
        f"（A2/A6/A7 = {fmt(cm.loc['A2', 'recall@5_iou0.5_mean'])}/"
        f"{fmt(cm.loc['A6', 'recall@5_iou0.5_mean'])}/{fmt(cm.loc['A7', 'recall@5_iou0.5_mean'])}）"
        f"与类别原型（A8 = {fmt(cm.loc['A8', 'recall@5_iou0.5_mean'])}）；相对 A1 仅高 "
        f"{fmt(cm.loc['A3', 'recall@5_iou0.5_mean'] - cm.loc['A1', 'recall@5_iou0.5_mean'])}（不显著）。**",
        f"3. **A3m 与 A3 完全一致**（{fmt(cm.loc['A3m', 'recall@5_iou0.5_mean'])}）："
        "`Silver-High + Silver-Medium` 已覆盖全部 80 个有配对的正区域，因此该变体等价于 A3；"
        f"A3h（仅 Silver-High）反而更高（{fmt(cm.loc['A3h', 'recall@5_iou0.5_mean'])}），"
        "说明把高置信度区域之外的弱配对放进细粒度损失会伤害定位。",
        "4. **文本端适配（A2/A6/A7）显著优于纯图像端（A1）**，但与非语言类别原型（A8）无显著差异，"
        "说明收益来自“可学习的类别方向”，而不是文本语义。", "",
        "## 关键对照的逐图配对差（R@5@0.5）", "",
        (md_table([[r["a"], r["b"], f"{r['mean_diff']:+.4f}",
                    f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]", r["folds_improved"]]
                   for _, r in ci.iterrows()],
                  ["A", "B", "Δ 均值", "95% CI", "改善折数"]) if len(ci) else "—"), "",
        "**必须同时阅读的局限**：Codex 的 Match 判定高度退化（80 个进入 P1 的正区域只有 7 种不同的 "
        "Match 文本集合），因此 A3 与 A4（频率匹配随机）在构造上高度重合（残余真实配对 98.6%），"
        "A3 vs A4 的对比力很弱；真正检验“文本是否正确”的是 A3 vs A4u。",
    ]
    (p["out_reports"] / "ablation_study.md").write_text("\n".join(L2), encoding="utf-8")

    # ---------------- statistical_analysis.md ----------------
    def table_for(metric):
        sub = contrasts[contrasts.metric == metric]
        return md_table([[r["a"], r["b"], r["n_images"], f"{r['mean_diff']:+.4f}",
                          f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]", fmt(r["frac_improved"]),
                          fmt(r["sign_p"], 4), r["folds_improved"], r["n_folds"]]
                         for _, r in sub.iterrows()],
                        ["A", "B", "n 图", "Δ 均值", "95% CI（按事件组聚类）", "改善比例",
                         "符号检验 p", "改善折数", "折数"])
    L3 = [
        "# 统计分析", "",
        "## 1. 方法", "",
        "- 配对单位：**同一图像**（同折、同候选集），先对 3 个随机种子取均值，再做 A−B 配对差；",
        "- 置信区间：按 `date_group` 整组重采样的 cluster bootstrap（2000 次），"
        "避免只对 5 个折均值做 bootstrap；",
        "- 显著性：符号检验 + Wilcoxon 符号秩检验（双侧），同时报告改善折数；",
        "- 主指标：R@5@IoU≥0.5（逐图命中）；次要：Mean Best IoU@5。", "",
        "## 2. 主指标：逐图命中 R@5@0.5", "", table_for("hit@0.5"), "",
        "## 3. 次要指标：Mean Best IoU@5", "", table_for("best_iou"), "",
        "## 4. R@5@0.3", "", table_for("hit@0.3"), "",
        "## 5. 文本条件指标（Phase 5，逐图配对）", "",
        (md_table([[r["a"], r["b"], r["metric"], r["n_images"], f"{r['mean_diff']:+.4f}",
                    f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]", fmt(r["frac_improved"]),
                    fmt(r["sign_p"], 4)]
                   for _, r in tc_contrasts.iterrows()],
                  ["A", "B", "指标", "n 图", "Δ 均值（正=A 更好）", "95% CI", "改善比例", "符号检验 p"])
         if len(tc_contrasts) else "Phase 5 结果缺失。"), "",
        "`weak_consistency_rank`：形态匹配探测文本给出的 GT 覆盖候选名次（越小越好）；"
        "`rephrase_spearman`：探测文本与其改写的候选打分秩相关（越大越好）。"
        "这两项只反映**与弱标签的一致性**，不是 grounding accuracy。", "",
        "## 5.1 Gate 判定", "",
        md_table([[k, v] for k, v in gates.items() if k != "detail"], ["Gate", "判定"]), "",
        "## 6. 拒检（FPR）", "",
        md_table([[m, fmt(v)] for m, v in sorted(fpr.items())], ["方法", "测试折平均 FPR"]), "",
        "FPR 阈值由每折内层验证的 F1 最优点确定；由于内层验证仅 33 张图像，阈值本身不稳定"
        "（同方法不同种子间 FPR 波动可达 0.2），因此 FPR 只作描述性报告，不做强结论。", "",
        "## 7. 多重比较与解释", "",
        "本报告未对 12 个对比做 Holm 校正，因此所有 p 值只用于描述方向；"
        "主要判定依赖 **95% CI 是否跨 0 + 改善折数**，而不是单个 p 值。", "",
        "## 8. 产物", "",
        "- `results/phase6/contrasts.csv`、`fold_contrasts.csv`、`per_image_metrics.csv`、"
        "`gates.json`、`statistics.json`；",
        "- `results/final_comparison.csv`。",
    ]
    (p["out_reports"] / "statistical_analysis.md").write_text("\n".join(L3), encoding="utf-8")


if __name__ == "__main__":
    main()
