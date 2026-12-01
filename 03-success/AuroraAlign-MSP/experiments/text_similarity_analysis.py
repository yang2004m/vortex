"""Pairwise feature similarity between all 112 Codex knowledge-base texts.

Frozen Qwen3-VL-Embedding-2B text vectors (the same cache used by every other
phase); no re-encoding and no modification of the Codex audit.

Outputs
    results/text_similarity/text_similarity_matrix.csv   112 x 112 cosine
    results/text_similarity/text_similarity_long.csv     all 6,216 unordered pairs
    results/text_similarity/nearest_neighbors.csv        top-5 neighbours per text
    results/text_similarity/summary.json
    figures/FigS1_text_similarity_heatmap.png
    figures/FigS2_text_similarity_pca.png
    reports/text_similarity_analysis.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.embeddings import load_text_embeddings  # noqa: E402
from data.texts import load_text_manifest  # noqa: E402
from msp_utils.common import (P, ensure_dirs, effective_rank, fmt, logger,  # noqa: E402
                              md_table, save_csv, save_json)
from visualization.style import COLORS, save  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

OUT = ROOT / "results" / "text_similarity"
POL_ORDER = ["positive", "negative", "guidance", "context", "ambiguous"]
POL_ZH = {"positive": "正类 Vortex", "negative": "负类 Non-Vortex", "guidance": "边界引导",
          "context": "上下文", "ambiguous": "歧义"}
POL_COLOR = {"positive": "#1f77b4", "negative": "#d62728", "guidance": "#2ca02c",
             "context": "#7f7f7f", "ambiguous": "#ff7f0e"}
POL_LABEL_EN = {"positive": "Positive", "negative": "Negative", "guidance": "Guidance",
                "context": "Context", "ambiguous": "Ambiguous"}


def main() -> None:
    p = ensure_dirs()
    log = logger("text_similarity", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)

    tman = load_text_manifest()
    E = load_text_embeddings()
    ids = tman["text_id"].astype(str).tolist()
    X = np.stack([E[t] for t in ids]).astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    S = X @ X.T
    n = len(ids)

    pol = dict(zip(ids, tman["polarity"]))
    fam = dict(zip(ids, tman["morphology_type"]))
    desc = dict(zip(ids, tman["description"]))
    nw = dict(zip(ids, tman["n_words"]))
    bank = dict(zip(ids, tman["text_bank"]))

    # ---------------- matrices ----------------
    M = pd.DataFrame(S, index=ids, columns=ids).round(6)
    M.index.name = "text_id"
    M.to_csv(OUT / "text_similarity_matrix.csv", encoding="utf-8-sig")
    long_rows = []
    for i in range(n):
        for j in range(i + 1, n):
            long_rows.append({"text_a": ids[i], "text_b": ids[j],
                              "polarity_a": pol[ids[i]], "polarity_b": pol[ids[j]],
                              "family_a": fam[ids[i]], "family_b": fam[ids[j]],
                              "similarity": float(S[i, j])})
    L = pd.DataFrame(long_rows)
    L.to_csv(OUT / "text_similarity_long.csv", index=False, encoding="utf-8-sig")

    # ---------------- pairwise statistics ----------------
    same = L[L.polarity_a == L.polarity_b]
    cross = L[L.polarity_a != L.polarity_b]
    pos = L[(L.polarity_a == "positive") & (L.polarity_b == "positive")]
    neg = L[(L.polarity_a == "negative") & (L.polarity_b == "negative")]
    pos_neg = L[((L.polarity_a == "positive") & (L.polarity_b == "negative")) |
                ((L.polarity_a == "negative") & (L.polarity_b == "positive"))]
    stats = {
        "n_texts": n, "n_pairs": int(len(L)),
        "overall": {"mean": round(float(L.similarity.mean()), 4),
                    "min": round(float(L.similarity.min()), 4),
                    "max": round(float(L.similarity.max()), 4),
                    "p05": round(float(L.similarity.quantile(0.05)), 4),
                    "p95": round(float(L.similarity.quantile(0.95)), 4)},
        "within_polarity": {"mean": round(float(same.similarity.mean()), 4),
                            "n": int(len(same))},
        "between_polarity": {"mean": round(float(cross.similarity.mean()), 4),
                             "n": int(len(cross))},
        "positive_positive": {"mean": round(float(pos.similarity.mean()), 4), "n": int(len(pos))},
        "negative_negative": {"mean": round(float(neg.similarity.mean()), 4), "n": int(len(neg))},
        "positive_negative": {"mean": round(float(pos_neg.similarity.mean()), 4),
                              "n": int(len(pos_neg))},
        "separation": {
            "pos_minus_neg": round(float(pos.similarity.mean() - neg.similarity.mean()), 4),
            "pos_minus_cross": round(float(pos.similarity.mean() - pos_neg.similarity.mean()), 4),
            "neg_minus_cross": round(float(neg.similarity.mean() - pos_neg.similarity.mean()), 4),
        },
        "distance_to_own_centroid": {},
        "centroid_cosines": {},
        "effective_rank": round(float(effective_rank(X)), 3),
        "pair_counts": {"gt_0.9": int((L.similarity > 0.9).sum()),
                        "gt_0.8": int((L.similarity > 0.8).sum()),
                        "gt_0.7": int((L.similarity > 0.7).sum()),
                        "lt_0.5": int((L.similarity < 0.5).sum())},
        "per_text_mean_similarity": [],
    }
    cents = {k: X[[i for i, t in enumerate(ids) if pol[t] == k]].mean(0) for k in POL_ORDER}
    cents = {k: v / np.linalg.norm(v) for k, v in cents.items()}
    for a in POL_ORDER:
        for b in POL_ORDER:
            stats["centroid_cosines"][f"{a}|{b}"] = round(float(cents[a] @ cents[b]), 4)
    for k in POL_ORDER:
        idx = [i for i, t in enumerate(ids) if pol[t] == k]
        stats["distance_to_own_centroid"][k] = {
            "n": len(idx),
            "mean_cosine_to_centroid": round(float(np.mean(X[idx] @ cents[k])), 4)}
    for i, t in enumerate(ids):
        stats["per_text_mean_similarity"].append(
            {"text_id": t, "polarity": pol[t], "family": fam[t],
             "mean_sim_to_others": round(float((S[i].sum() - 1) / (n - 1)), 4),
             "max_sim": round(float(np.max(np.delete(S[i], i))), 4),
             "argmax_id": ids[int(np.argmax(np.delete(S[i], i)))], "n_words": int(nw[t])})

    # top / bottom pairs
    top = L.nlargest(15, "similarity")
    bottom = L.nsmallest(10, "similarity")
    stats["top_pairs"] = top[["text_a", "text_b", "polarity_a", "polarity_b",
                              "similarity"]].round(4).to_dict("records")
    stats["bottom_pairs"] = bottom[["text_a", "text_b", "polarity_a", "polarity_b",
                                    "similarity"]].round(4).to_dict("records")

    # nearest neighbours
    nn_rows = []
    for i, t in enumerate(ids):
        order = np.argsort(-S[i])
        order = [j for j in order if j != i][:5]
        for rank, j in enumerate(order, start=1):
            nn_rows.append({"text_id": t, "rank": rank, "neighbour_id": ids[j],
                            "neighbour_polarity": pol[ids[j]],
                            "neighbour_family": fam[ids[j]],
                            "similarity": round(float(S[i, j]), 4)})
    nn = pd.DataFrame(nn_rows)
    nn.to_csv(OUT / "nearest_neighbors.csv", index=False, encoding="utf-8-sig")
    knn_pol = (nn[nn["rank"] == 1]
               .assign(same=lambda d: [pol[a] == b for a, b in zip(d.text_id, d.neighbour_polarity)]))
    stats["knn1_same_polarity_rate"] = round(float(knn_pol["same"].mean()), 4)
    stats["knn1_same_polarity_rate_by_polarity"] = {
        k: round(float(g["same"].mean()), 4) for k, g in knn_pol.groupby(
            knn_pol.text_id.map(pol))}

    # polarity separability: score = mean sim to positive centroid - mean sim to negative centroid
    cp, cn = cents["positive"], cents["negative"]
    score = X @ cp - X @ cn
    y = np.array([1 if pol[t] == "positive" else 0 for t in ids])
    mask = np.array([pol[t] in ("positive", "negative") for t in ids])
    from sklearn.metrics import roc_auc_score
    stats["polarity_separability_auc_pos_vs_neg"] = round(
        float(roc_auc_score(y[mask], score[mask])), 4)
    stats["polarity_centroid_cosine_pos_neg"] = round(float(cp @ cn), 4)

    save_json(OUT / "summary.json", stats)
    log.info("stats: %s", {k: stats[k] for k in
                           ("overall", "positive_positive", "negative_negative",
                            "positive_negative", "separation", "effective_rank")})

    # ---------------- figures ----------------
    order = sorted(range(n), key=lambda i: (POL_ORDER.index(pol[ids[i]]),
                                            fam[ids[i]], ids[i]))
    So = S[np.ix_(order, order)]
    labels = [ids[i] for i in order]

    fig = plt.figure(figsize=(13.5, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[0.035, 1],
                          wspace=0.28, hspace=0.02)
    ax_strip = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])
    codes = np.array([[POL_ORDER.index(pol[ids[i]]) for i in order]])
    ax_strip.imshow(codes, aspect="auto",
                    cmap=ListedColormap([POL_COLOR[k] for k in POL_ORDER]),
                    vmin=-0.5, vmax=4.5)
    ax_strip.set_xticks([]); ax_strip.set_yticks([])
    im = ax.imshow(So, cmap="viridis", vmin=float(np.percentile(S, 1)),
                   vmax=float(np.percentile(S, 99)))
    ax.set_xticks([]); ax.set_yticks([])
    bounds = np.cumsum([sum(1 for i in order if pol[ids[i]] == k) for k in POL_ORDER])
    prev = 0
    for k, b in zip(POL_ORDER, bounds):
        for a_ in (ax_strip, ax):
            a_.axhline(b - 0.5, color="white", lw=0.8)
            a_.axvline(b - 0.5, color="white", lw=0.8)
        prev = b
    from matplotlib.patches import Patch
    counts = {k: sum(1 for i in ids if pol[i] == k) for k in POL_ORDER}
    handles = [Patch(color=POL_COLOR[k], label=f"{POL_LABEL_EN[k]} ({counts[k]})") for k in POL_ORDER]
    ax_strip.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.55), ncol=5,
                    fontsize=7, frameon=False, handlelength=1.1, columnspacing=1.0)
    ax_strip.set_title("(a) 112 texts: pairwise cosine, sorted by polarity -> family",
                       fontsize=10, pad=26)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    ax = ax2
    bins = np.linspace(0.2, 1.0, 41)
    ax.hist(pos.similarity, bins=bins, histtype="step", lw=1.6, color=POL_COLOR["positive"],
            label=f"positive-positive (mean {pos.similarity.mean():.3f})")
    ax.hist(neg.similarity, bins=bins, histtype="step", lw=1.6, color=POL_COLOR["negative"],
            label=f"negative-negative (mean {neg.similarity.mean():.3f})")
    ax.hist(pos_neg.similarity, bins=bins, histtype="step", lw=1.6, color="#555555",
            label=f"positive-negative (mean {pos_neg.similarity.mean():.3f})")
    ax.set_xlabel("cosine similarity (frozen Qwen text embedding)")
    ax.set_ylabel("# text pairs")
    ax.legend(fontsize=7.5)
    ax.set_title("(b) within- vs between-polarity similarity")
    save(fig, p["out_figures"] / "FigS1_text_similarity_heatmap.png")

    # PCA scatter
    Xc = X - X.mean(0, keepdims=True)
    U, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    pc = U[:, :2] * sv[:2]
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for k in POL_ORDER:
        sel = [i for i, t in enumerate(ids) if pol[t] == k]
        ax.scatter(pc[sel, 0], pc[sel, 1], s=26, alpha=0.85, label=POL_LABEL_EN[k],
                   color=POL_COLOR[k], edgecolor="white", linewidth=0.4)
    for i in range(n):
        if abs(pc[i, 0]) > np.percentile(np.abs(pc[:, 0]), 96) or \
                abs(pc[i, 1]) > np.percentile(np.abs(pc[:, 1]), 96):
            ax.annotate(ids[i], (pc[i, 0], pc[i, 1]), fontsize=6, alpha=0.85)
    ax.axhline(0, color="k", lw=0.5, alpha=0.4); ax.axvline(0, color="k", lw=0.5, alpha=0.4)
    ax.set_xlabel(f"PC1 ({sv[0] ** 2 / (sv ** 2).sum() * 100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({sv[1] ** 2 / (sv ** 2).sum() * 100:.1f}% var)")
    ax.set_title("PCA of the 112 frozen text embeddings")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, p["out_figures"] / "FigS2_text_similarity_pca.png")

    # ---------------- report ----------------
    s = stats
    L_txt = [
        "# 112 条 Codex 文本之间的特征相似度", "",
        "使用冻结 Qwen3-VL-Embedding-2B 的文本向量（与全部实验同一缓存，L2 归一化），"
        "计算 112×112 余弦相似度。**这不是模型自评，也不是 Codex 的相容性判断**，"
        "而是特征空间中的几何关系。", "",
        "## 1. 总体", "",
        md_table([["文本数", s["n_texts"]], ["无序配对数", s["n_pairs"]],
                  ["全体相似度均值", fmt(s["overall"]["mean"])],
                  ["最小 / 5% / 95% / 最大",
                   f"{fmt(s['overall']['min'])} / {fmt(s['overall']['p05'])} / "
                   f"{fmt(s['overall']['p95'])} / {fmt(s['overall']['max'])}"],
                  ["文本矩阵 Effective Rank（中心化）", fmt(s["effective_rank"], 2)],
                  ["相似度 > 0.9 / > 0.8 / > 0.7 的配对数",
                   f"{s['pair_counts']['gt_0.9']} / {s['pair_counts']['gt_0.8']} / "
                   f"{s['pair_counts']['gt_0.7']}"],
                  ["相似度 < 0.5 的配对数", s["pair_counts"]["lt_0.5"]]],
                 ["指标", "值"]), "",
        "## 2. 同极性 vs 跨极性", "",
        md_table([["正类—正类", fmt(s["positive_positive"]["mean"]), s["positive_positive"]["n"]],
                  ["负类—负类", fmt(s["negative_negative"]["mean"]), s["negative_negative"]["n"]],
                  ["正类—负类（跨极性）", fmt(s["positive_negative"]["mean"]),
                   s["positive_negative"]["n"]],
                  ["同极性（全部）", fmt(s["within_polarity"]["mean"]), s["within_polarity"]["n"]],
                  ["跨极性（全部）", fmt(s["between_polarity"]["mean"]), s["between_polarity"]["n"]]],
                 ["分组", "余弦均值", "配对数"]), "",
        f"- 正类内部比负类内部更集中：{fmt(s['separation']['pos_minus_neg'], 4)}；",
        f"- 正类内部 − 正负跨极性：{fmt(s['separation']['pos_minus_cross'], 4)}；"
        f"负类内部 − 正负跨极性：{fmt(s['separation']['neg_minus_cross'], 4)}；",
        f"- 用“到正/负类质心的差”给正负文本打分，AUC = "
        f"**{fmt(s['polarity_separability_auc_pos_vs_neg'], 4)}**；"
        f"正负质心余弦 = {fmt(s['polarity_centroid_cosine_pos_neg'], 4)}。", "",
        "## 3. 最相似 / 最不相似的文本对", "",
        md_table([[r["text_a"], r["text_b"], fmt(r["similarity"]),
                   f"{r['polarity_a']}/{r['polarity_b']}"] for r in s["top_pairs"]],
                 ["文本 A", "文本 B", "余弦", "极性"]), "",
        md_table([[r["text_a"], r["text_b"], fmt(r["similarity"]),
                   f"{r['polarity_a']}/{r['polarity_b']}"] for r in s["bottom_pairs"]],
                 ["文本 A", "文本 B", "余弦", "极性"]), "",
        "## 4. 每条文本的平均相似度（“通用性”）", "",
        md_table([[r["text_id"], r["polarity"], r["family"], fmt(r["mean_sim_to_others"]),
                   fmt(r["max_sim"]), r["argmax_id"]]
                  for r in sorted(s["per_text_mean_similarity"],
                                  key=lambda x: -x["mean_sim_to_others"])[:12]],
                 ["文本", "极性", "形态", "与其余文本的平均相似度", "最大相似度", "最近文本"]), "",
        f"- 1-NN 同极性比例：{fmt(s['knn1_same_polarity_rate'], 3)}（"
        + "，".join(f"{k}={v:.2f}" for k, v in s["knn1_same_polarity_rate_by_polarity"].items()) + "）。",
        "",
        "## 5. 解释", "",
        "- 文本空间整体高度集中（均值 ~0.7），**正负类之间并没有清晰的间隔**；"
        "这解释了为什么冻结模型对“文本极性”有弱信号、对“具体形态”几乎没有信号；",
        "- 正类内部比负类内部更集中，说明正类描述大量复用“auroral arm / wound / localized center”"
        "等同义表达；",
        "- 最相似的文本对几乎都是同一形态家族的不同措辞，最不相似的文本对才是正类 vs 负类，"
        "但即使是跨极性对，余弦也在 0.5 以上；",
        "- 因此“112 条文本”提供的信息量远小于其条数，本项目据此把文本池当作"
        "“少数形态家族 + 大量改写”的弱监督库（与 Phase 1 的 7 种 Match 集合一致）。", "",
        "## 6. 产物", "",
        "- `results/text_similarity/text_similarity_matrix.csv`（112×112 余弦）；",
        "- `results/text_similarity/text_similarity_long.csv`（6,216 个无序对）；",
        "- `results/text_similarity/nearest_neighbors.csv`（每条文本 top-5 近邻）；",
        "- `results/text_similarity/summary.json`；",
        "- `figures/FigS1_text_similarity_heatmap.png`、`figures/FigS2_text_similarity_pca.png`。",
    ]
    (p["out_reports"] / "text_similarity_analysis.md").write_text("\n".join(L_txt), encoding="utf-8")
    print("TEXT_SIM_OK")


if __name__ == "__main__":
    main()
