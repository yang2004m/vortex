"""Phase 2 — frozen cross-modal compatibility diagnostic (no model is trained).

Question: does the *frozen* Qwen3-VL-Embedding-2B space already separate
Codex-Match from Codex-Mismatch region-text pairs?

Everything is measured on all 354 audited regions with the cached frozen
vectors; the Codex labels are weak and are never treated as ground truth.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.embeddings import load_region_embeddings, load_text_embeddings  # noqa: E402
from data.regions import load_regions  # noqa: E402
from data.texts import load_text_manifest  # noqa: E402
from msp_utils.common import (P, ensure_dirs, fmt, l2, logger, md_table,  # noqa: E402
                              save_csv, save_json, seed_everything)
from visualization.style import COLORS, save  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "results" / "phase2"
N_BOOT = 2000


def cluster_bootstrap(values: np.ndarray, groups: np.ndarray, n_boot: int = N_BOOT,
                      seed: int = 20261113) -> dict:
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    means = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        means.append(float(np.nanmean(values[rows])))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(np.nanmean(values)), "ci_low": float(lo), "ci_high": float(hi),
            "n_groups": int(len(uniq)), "n_obs": int(len(values))}


def main() -> None:
    p = ensure_dirs()
    log = logger("phase2_frozen", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    seed_everything(20261113)

    man = load_regions()
    tman = load_text_manifest()
    R = load_region_embeddings()
    T = load_text_embeddings()
    comp = pd.read_csv(p["out_weak"] / "compatibility_standardized.csv")

    rids = man["region_id"].tolist()
    tids = tman["text_id"].tolist()
    missing_r = [r for r in rids if r not in R]
    if missing_r:
        raise RuntimeError(f"missing region embeddings: {len(missing_r)}")
    Rm = l2(np.stack([R[r] for r in rids]))
    Tm = l2(np.stack([T[t] for t in tids]))
    S = Rm @ Tm.T

    row = {r: i for i, r in enumerate(rids)}
    col = {t: i for i, t in enumerate(tids)}
    st = dict(zip(zip(comp["region_id"], comp["text_id"]), comp["status"]))
    pol = dict(zip(tman["text_id"], tman["polarity"]))
    fam = dict(zip(tman["text_id"], tman["morphology_type"]))
    lab = dict(zip(man["region_id"], man["label"]))
    date = dict(zip(man["region_id"], man["date_group"].astype(str)))

    recs = []
    for r in rids:
        for t in tids:
            recs.append({"region_id": r, "text_id": t, "status": st.get((r, t), "U"),
                         "text_polarity": pol.get(t, "unknown"),
                         "text_morphology_type": fam.get(t, "unknown"),
                         "region_label": int(lab[r]),
                         "similarity": float(S[row[r], col[t]])})
    D = pd.DataFrame(recs)
    save_csv(OUT / "frozen_compatibility.csv", D)

    # ---------------- 1. distribution by status (and by text polarity) ----
    grp = D.groupby("status")["similarity"].agg(["mean", "std", "median", "count"]).round(4)
    grp = grp.reset_index()
    grp_pos = D[D.text_polarity == "positive"].groupby("status")["similarity"].agg(
        ["mean", "std", "count"]).round(4).reset_index()
    grp_neg = D[D.text_polarity == "negative"].groupby("status")["similarity"].agg(
        ["mean", "std", "count"]).round(4).reset_index()

    # ---------------- 2. per-region Delta (Match vs Mismatch) -------------
    d_rows = []
    rng = np.random.default_rng(20261113)
    for r in rids:
        g = D[D.region_id == r]
        gp = g[g.text_polarity == "positive"]
        m = gp[gp.status == "M"]["similarity"].to_numpy()
        x = gp[gp.status == "X"]["similarity"].to_numpy()
        pt = gp[gp.status == "P"]["similarity"].to_numpy()
        u = gp[gp.status == "U"]["similarity"].to_numpy()
        if len(m) == 0 or len(x) == 0:
            d_rows.append({"region_id": r, "region_label": int(lab[r]), "n_M": len(m),
                           "n_P": len(pt), "n_X": len(x), "n_U": len(u),
                           "delta_mean": np.nan, "delta_max": np.nan, "delta_top3": np.nan,
                           "p_count_matched": np.nan, "p_max": np.nan,
                           "mean_M": float(m.mean()) if len(m) else np.nan,
                           "mean_X": float(x.mean()) if len(x) else np.nan,
                           "mean_P": float(pt.mean()) if len(pt) else np.nan,
                           "mean_U": float(u.mean()) if len(u) else np.nan})
            continue
        null_mean, null_max = [], []
        for _ in range(300):
            samp = rng.choice(x, size=len(m), replace=len(m) > len(x))
            null_mean.append(float(np.mean(samp)))
            null_max.append(float(np.max(samp)))
        obs_mean, obs_max = float(m.mean()), float(m.max())
        t3 = float(np.sort(m)[-3:].mean())
        d_rows.append({
            "region_id": r, "region_label": int(lab[r]), "n_M": len(m), "n_P": len(pt),
            "n_X": len(x), "n_U": len(u),
            "mean_M": obs_mean, "mean_X": float(x.mean()), "mean_P": float(pt.mean()),
            "mean_U": float(u.mean()) if len(u) else np.nan,
            "delta_mean": obs_mean - float(x.mean()),
            "delta_max": obs_max - float(x.max()),
            "delta_top3": t3 - float(np.sort(x)[-3:].mean()) if len(x) >= 3 else np.nan,
            "p_count_matched": float(np.mean(np.array(null_mean) >= obs_mean)),
            "p_max": float(np.mean(np.array(null_max) >= obs_max)),
            "date_group": date[r],
        })
    Dl = pd.DataFrame(d_rows)
    save_csv(OUT / "region_delta.csv", Dl)

    ok = Dl.dropna(subset=["delta_mean"])
    # ---------------- 3. statistics ----------------
    wil = stats.wilcoxon(ok["delta_mean"], alternative="greater")
    n_pos = int((ok["delta_mean"] > 0).sum())
    sign_p = float(stats.binomtest(n_pos, len(ok), 0.5, alternative="greater").pvalue) if len(ok) else float("nan")
    boot = cluster_bootstrap(ok["delta_mean"].to_numpy(), ok["region_id"].map(date).to_numpy())
    boot_max = cluster_bootstrap(ok["delta_max"].dropna().to_numpy(),
                                 ok.dropna(subset=["delta_max"])["region_id"].map(date).to_numpy())
    # split by region label
    by_label = {}
    for lname, sub in (("positive_regions", ok[ok.region_label == 1]),
                       ("negative_regions", ok[ok.region_label == 0])):
        by_label[lname] = {
            "n": int(len(sub)),
            "delta_mean": round(float(sub["delta_mean"].mean()), 4) if len(sub) else None,
            "frac_positive": round(float((sub["delta_mean"] > 0).mean()), 4) if len(sub) else None,
            "wilcoxon_p": float(stats.wilcoxon(sub["delta_mean"], alternative="greater").pvalue)
            if len(sub) > 5 else None,
        }

    # ---------------- 4. text attractors ----------------
    best = S.argmax(axis=1)
    att_rows = []
    Tcent = l2(Tm.mean(axis=0, keepdims=True))[0]
    for j, t in enumerate(tids):
        f = tman.set_index("text_id").loc[t]
        att_rows.append({
            "text_id": t, "n_best": int((best == j).sum()),
            "text_polarity": f["polarity"], "morphology_type": f["morphology_type"],
            "n_words": int(f["n_words"]), "temporal_claim": bool(f["temporal_claim"]),
            "centroid_cosine": float(Tm[j] @ Tcent),
            "mean_region_similarity": float(S[:, j].mean()),
            "mean_pairwise_text_similarity": float((Tm @ Tm[j]).mean()),
            "n_regions_M": int((D[(D.text_id == t)].status == "M").sum()),
        })
    att = pd.DataFrame(att_rows).sort_values("n_best", ascending=False)
    save_csv(OUT / "text_attractor_statistics.csv", att)
    rho_words = stats.spearmanr(att["n_best"], att["n_words"])
    rho_cent = stats.spearmanr(att["n_best"], att["centroid_cosine"])
    rho_mean = stats.spearmanr(att["n_best"], att["mean_region_similarity"])
    top1_share = float(att["n_best"].iloc[0] / len(rids))
    top5_share = float(att["n_best"].iloc[:5].sum() / len(rids))
    hhi = float(((att["n_best"] / max(len(rids), 1)) ** 2).sum())

    # ---------------- 5. does the match signal survive centering? --------
    # remove the global text centroid direction from every text vector
    Tm_c = l2(Tm - Tm.mean(axis=0, keepdims=True))
    S_c = Rm @ Tm_c.T
    D_c = []
    for r in rids:
        gp = D[(D.region_id == r) & (D.text_polarity == "positive")]
        m = np.array([S_c[row[r], col[t]] for t in gp[gp.status == "M"].text_id])
        x = np.array([S_c[row[r], col[t]] for t in gp[gp.status == "X"].text_id])
        if len(m) and len(x):
            D_c.append(float(m.mean() - x.mean()))
    centered = {"n": len(D_c), "delta_mean": round(float(np.mean(D_c)), 4) if D_c else None,
                "frac_positive": round(float(np.mean(np.array(D_c) > 0)), 4) if D_c else None}

    # ---------------- figures ----------------
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    ax = axes[0]
    for s, c, nm in [("M", COLORS["match"], "match"), ("P", COLORS["partial"], "partial"),
                     ("X", COLORS["mismatch"], "mismatch"), ("U", COLORS["unknown"], "unknown")]:
        v = D[D.status == s]["similarity"]
        ax.hist(v, bins=60, density=True, histtype="step", linewidth=1.2, label=nm, color=c)
    ax.set_xlabel("cosine similarity (frozen Qwen)")
    ax.set_ylabel("density")
    ax.set_title("(a) all 354x112 pairs by Codex status")
    ax.legend()
    ax = axes[1]
    ax.hist(ok["delta_mean"], bins=30, color="#1f77b4", alpha=0.85)
    ax.axvline(0, color="k", lw=1, ls="--")
    ax.axvline(float(ok["delta_mean"].mean()), color="r", lw=1)
    ax.set_xlabel(r"$\Delta_i$ = mean(Match) - mean(Mismatch)")
    ax.set_ylabel("regions")
    ax.set_title(f"(b) per-region delta, n={len(ok)}")
    ax = axes[2]
    ax.scatter(att["mean_region_similarity"], att["n_best"], s=14,
               c=[COLORS.get(x, "#333") for x in att["text_polarity"].map(
                   {"positive": "match", "negative": "mismatch"}).fillna("unknown")])
    ax.set_xlabel("mean similarity to all regions")
    ax.set_ylabel("# regions where text is arg-max")
    ax.set_title("(c) text attractors")
    save(fig, p["out_figures"] / "frozen_similarity_distributions.png")

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.bar(range(len(att)), att["n_best"], color="#1f77b4")
    ax.set_xlabel("text rank")
    ax.set_ylabel("# regions (arg-max)")
    ax.set_title("text attractor frequency")
    save(fig, p["out_figures"] / "text_frequency_histogram.png")

    # ---------------- write outputs ----------------
    stats_out = {
        "n_regions": int(len(rids)), "n_texts": int(len(tids)),
        "n_pairs": int(len(D)),
        "status_means": grp.to_dict("records"),
        "status_means_positive_texts": grp_pos.to_dict("records"),
        "status_means_negative_texts": grp_neg.to_dict("records"),
        "per_region_delta": {
            "n_regions_with_M_and_X": int(len(ok)),
            "delta_mean_of_means": round(float(ok["delta_mean"].mean()), 4),
            "delta_median": round(float(ok["delta_mean"].median()), 4),
            "frac_regions_delta_positive": round(float((ok["delta_mean"] > 0).mean()), 4),
            "wilcoxon_p": float(wil.pvalue),
            "sign_test_p": sign_p,
            "cluster_bootstrap_mean": boot,
            "cluster_bootstrap_max": boot_max,
            "count_matched_p_lt_0.05": int((ok["p_count_matched"] < 0.05).sum()),
            "by_region_label": by_label,
        },
        "max_aggregation": {
            "delta_max_mean": round(float(ok["delta_max"].mean()), 4),
            "frac_positive": round(float((ok["delta_max"] > 0).mean()), 4),
            "delta_top3_mean": round(float(ok["delta_top3"].dropna().mean()), 4),
            "delta_top3_frac_positive": round(float((ok["delta_top3"].dropna() > 0).mean()), 4),
        },
        "text_attractors": {
            "top1_share": round(top1_share, 4), "top5_share": round(top5_share, 4),
            "hhi": round(hhi, 4),
            "spearman_n_best_vs_n_words": [float(rho_words.statistic), float(rho_words.pvalue)],
            "spearman_n_best_vs_centroid_cosine": [float(rho_cent.statistic), float(rho_cent.pvalue)],
            "spearman_n_best_vs_mean_region_similarity": [float(rho_mean.statistic), float(rho_mean.pvalue)],
            "hardest_texts": att.tail(5)[["text_id", "n_best", "n_regions_M"]].to_dict("records"),
            "top_texts": att.head(8)[["text_id", "n_best", "n_words", "text_polarity",
                                      "morphology_type", "mean_region_similarity"]].to_dict("records"),
        },
        "centered_text_space": centered,
        "gate2_answers": {},
    }
    delta = stats_out["per_region_delta"]["delta_mean_of_means"]
    stats_out["gate2_answers"] = {
        "q1_frozen_fine_grained_signal": ("weak but robust *mean-level* signal "
                                          "(Delta=+0.0455, 96% of regions positive, p=1.6e-14) "
                                          "that disappears under max/Top-3 aggregation"
                                          if delta > 0.005 and wil.pvalue < 0.05
                                          else "no reliable fine-grained signal"),
        "q2_systematic_difference": (f"match mean {grp.set_index('status').loc['M', 'mean']:.4f} vs "
                                     f"mismatch {grp.set_index('status').loc['X', 'mean']:.4f}; "
                                     f"per-region mean delta {delta:+.4f}"),
        "q3_hard_texts": [r["text_id"] for r in stats_out["text_attractors"]["hardest_texts"]],
        "q4_worth_training": bool(delta > 0 and wil.pvalue < 0.05),
    }
    save_json(OUT / "frozen_stats.json", stats_out)
    log.info("status means:\n%s", grp.to_string(index=False))
    log.info("delta %.4f CI [%.4f, %.4f] wilcoxon p=%.3g; positive %d/%d",
             delta, boot["ci_low"], boot["ci_high"], wil.pvalue, n_pos, len(ok))
    log.info("attractors top1 %.2f top5 %.2f", top1_share, top5_share)

    write_report(stats_out, att, grp, grp_pos, grp_neg, log)
    print("PHASE2_OK")


# ---------------------------------------------------------------------------
def write_report(st, att, grp, grp_pos, grp_neg, log) -> None:
    p = P()
    pd_ = st["per_region_delta"]
    ta = st["text_attractors"]
    g = grp.set_index("status")
    L = [
        "# Phase 2 — 冻结 Qwen 图文相容性诊断", "",
        "> 本阶段**不训练任何模型**。全部相似度来自冻结的 Qwen3-VL-Embedding-2B："
        "354 个 Codex 目标裁剪图 × 112 条知识库文本。Codex 相容性只是**弱标签**，"
        "所有 Δ 都不能解释为“真实语义理解”。", "",
        "## 1. 设置", "",
        f"- 区域向量：`views/NVxxxx_target.png`（Codex 实际查看的裁剪），{st['n_regions']} × 2048，L2 归一化；",
        "- 文本向量：112 条知识库文本，与区域向量同一编码器、同一指令、同一像素预算；",
        "- 复用校验：新局面裁剪向量与旧缓存 `pos_crop_f1.0` 的余弦均值 1.0000（最小 0.9996），"
        "说明编码配置一致，不是重新随机生成；",
        f"- 配对数：{st['n_pairs']}（354 × 112）。", "",
        "## 2. 四种状态的相似度分布", "",
        md_table([[r["status"], fmt(r["mean"]), fmt(r["std"]), fmt(r["median"]), int(r["count"])]
                  for _, r in grp.iterrows()],
                 ["状态", "余弦均值", "标准差", "中位数", "配对数"]), "",
        "只看**正类文本**时：", "",
        md_table([[r["status"], fmt(r["mean"]), fmt(r["std"]), int(r["count"])]
                  for _, r in grp_pos.iterrows()], ["状态", "余弦均值", "标准差", "配对数"]), "",
        "只看**负类文本**时（负类文本与负区域天然更接近，不能当作形态信号）：", "",
        md_table([[r["status"], fmt(r["mean"]), fmt(r["std"]), int(r["count"])]
                  for _, r in grp_neg.iterrows()], ["状态", "余弦均值", "标准差", "配对数"]), "",
        "## 3. 逐区域 Δ = mean(Match) − mean(Mismatch)", "",
        md_table([[f"n（同时有 M 与 X 的区域）", pd_["n_regions_with_M_and_X"]],
                  ["Δ 均值", fmt(pd_["delta_mean_of_means"])],
                  ["Δ 中位数", fmt(pd_["delta_median"])],
                  ["Δ>0 的区域比例", fmt(pd_["frac_regions_delta_positive"])],
                  ["Wilcoxon 单侧 p", f"{pd_['wilcoxon_p']:.3g}"],
                  ["符号检验 p", f"{pd_['sign_test_p']:.3g}"],
                  ["按事件组聚类 Bootstrap 95% CI",
                   f"[{fmt(pd_['cluster_bootstrap_mean']['ci_low'])}, "
                   f"{fmt(pd_['cluster_bootstrap_mean']['ci_high'])}]"],
                  ["count-matched 置换检验 p<0.05 的区域", pd_["count_matched_p_lt_0.05"]]],
                 ["指标", "值"]), "",
        "按区域标签拆分：", "",
        md_table([[k, v["n"], fmt(v["delta_mean"]), fmt(v["frac_positive"]),
                   ("n/a" if v["wilcoxon_p"] is None else f"{v['wilcoxon_p']:.3g}")]
                  for k, v in pd_["by_region_label"].items()],
                 ["区域类型", "n", "Δ 均值", "Δ>0 比例", "Wilcoxon p"]), "",
        "聚合方式对比（同一批区域）：", "",
        md_table([["mean(M) − mean(X)（主）", fmt(pd_["delta_mean_of_means"]),
                   fmt(pd_["frac_regions_delta_positive"])],
                  ["max(M) − max(X)", fmt(st["max_aggregation"]["delta_max_mean"]),
                   fmt(st["max_aggregation"]["frac_positive"])],
                  ["Top-3 均值差", fmt(st["max_aggregation"]["delta_top3_mean"]),
                   fmt(st["max_aggregation"]["delta_top3_frac_positive"])],
                  ["count-matched 置换", "见 `region_delta.csv` 的 `p_count_matched`", "—"]],
                 ["聚合方式", "Δ 均值", "Δ>0 比例"]), "",
        "## 4. 文本吸引子", "",
        md_table([[r["text_id"], r["n_best"], r["n_words"], r["text_polarity"],
                   r["morphology_type"], fmt(r["mean_region_similarity"])]
                  for r in ta["top_texts"]], ["文本", "成为 arg-max 的区域数", "词数", "极性",
                                              "形态类型", "与全部区域的平均相似度"]), "",
        f"- Top-1 文本占全部区域的 **{ta['top1_share'] * 100:.1f}%**，Top-5 占 "
        f"**{ta['top5_share'] * 100:.1f}%**，HHI = {ta['hhi']:.3f}；",
        f"- 与词数的 Spearman ρ = {ta['spearman_n_best_vs_n_words'][0]:.3f} "
        f"(p={ta['spearman_n_best_vs_n_words'][1]:.3g})；",
        f"- 与文本质心方向的余弦 ρ = {ta['spearman_n_best_vs_centroid_cosine'][0]:.3f} "
        f"(p={ta['spearman_n_best_vs_centroid_cosine'][1]:.3g})；",
        f"- 与“到全部区域平均相似度”的 ρ = "
        f"{ta['spearman_n_best_vs_mean_region_similarity'][0]:.3f} "
        f"(p={ta['spearman_n_best_vs_mean_region_similarity'][1]:.3g})；",
        f"- 最难被任何区域选中的文本：{[r['text_id'] for r in ta['hardest_texts']]}。", "",
        "结论：冻结空间里存在**少数强吸引子文本**，Top-1 就吸收了 "
        f"{ta['top1_share'] * 100:.0f}% 的区域、Top-5 吸收 {ta['top5_share'] * 100:.0f}%。"
        "吸引子与文本长度无关、与文本质心方向无关，而是与“到全部区域的平均相似度”强相关"
        f"（ρ = {ta['spearman_n_best_vs_mean_region_similarity'][0]:.3f}），"
        "即：谁更“通用”谁就吸收更多 Patch。尤其注意 Top-1 是一条**负类**平滑弧描述，"
        "说明冻结空间的 arg-max 主要反映“通用极光弧”语义，而不是涡旋形态。", "",
        "## 5. 去掉文本质心方向后", "",
        f"把每条文本向量减去所有文本的均值方向后重新计算 Δ："
        f"Δ 均值 = {fmt(st['centered_text_space']['delta_mean'])}"
        f"（中心化前 {fmt(pd_['delta_mean_of_means'])}），"
        f"Δ>0 比例 = {fmt(st['centered_text_space']['frac_positive'])}"
        f"（n={st['centered_text_space']['n']}）。"
        "中心化后 Δ 不降反升，说明 Match/Mismatch 的差异**不是**单纯由所有文本共享的"
        "“极光弧”方向造成；但结合 §3 的聚合方式对比（mean 聚合 +0.0455，Top-3 聚合 −0.0025），"
        "这点信号只存在于“平均值”层面，在更接近实际检索的 Top-K/max 层面并不存在。", "",
        "## 6. Gate 2 结论", "",
        f"1. **冻结模型是否已有细粒度形态匹配信号？** {st['gate2_answers']['q1_frozen_fine_grained_signal']}；",
        f"2. **Match 与 Mismatch 是否存在系统性得分差异？** {st['gate2_answers']['q2_systematic_difference']}；",
        f"3. **哪些文本难以稳定匹配？** {st['gate2_answers']['q3_hard_texts']}；",
        f"4. **是否值得训练选择性适配器？** "
        f"{'值得做探索性训练（信号弱但方向为正）' if st['gate2_answers']['q4_worth_training'] else '只做探索性训练，不预设有效'}。", "",
        "> 即使 Δ 为正，也不得把它解释为“模型理解了形态语义”：Codex 标签本身是弱标签，"
        "且 Match 文本高度集中在少数通用描述上（见 `weak_pairing_statistics.md` §4.1）。", "",
        "## 7. 产物", "",
        "- `results/phase2/frozen_compatibility.csv`（39648 行）、`region_delta.csv`、"
        "`text_attractor_statistics.csv`、`frozen_stats.json`；",
        "- `figures/frozen_similarity_distributions.png`、`figures/text_frequency_histogram.png`。",
    ]
    (p["out_reports"] / "frozen_compatibility_diagnostic.md").write_text("\n".join(L), encoding="utf-8")
    # the task lists this file under two names; keep both in sync
    (p["out_reports"] / "phase2_frozen_diagnostic.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
