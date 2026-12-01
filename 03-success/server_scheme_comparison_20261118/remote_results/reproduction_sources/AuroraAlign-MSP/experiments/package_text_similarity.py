"""Collect every text-similarity artifact into one self-contained folder.

Creates ``text_similarity_bundle/`` with the matrix, the full pair table, the
nearest-neighbour table, sorted previews, the summary JSON, both figures
(PNG + PDF), the analysis report and an index README.

The canonical copies under ``results/text_similarity/``, ``figures/`` and
``reports/`` are left untouched so the rest of the project (and the scripts that
regenerate them) keep working.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msp_utils.common import fmt, md_table  # noqa: E402

SRC_RES = ROOT / "results" / "text_similarity"
SRC_FIG = ROOT / "figures"
SRC_REP = ROOT / "reports" / "text_similarity_analysis.md"
BUNDLE = ROOT / "text_similarity_bundle"


def main() -> None:
    BUNDLE.mkdir(parents=True, exist_ok=True)
    tman = pd.read_csv(ROOT / "data/manifests/text_manifest.csv")
    desc = dict(zip(tman["text_id"], tman["description"]))
    fam = dict(zip(tman["text_id"], tman["morphology_type"]))
    pol = dict(zip(tman["text_id"], tman["polarity"]))
    nw = dict(zip(tman["text_id"], tman["n_words"]))

    # ---- copy canonical files -------------------------------------------
    copies = {
        SRC_RES / "text_similarity_matrix.csv": "01_similarity_matrix_112x112.csv",
        SRC_RES / "text_similarity_long.csv": "02_all_pairs_6216.csv",
        SRC_RES / "nearest_neighbors.csv": "03_nearest_neighbors_top5.csv",
        SRC_RES / "summary.json": "07_summary.json",
        SRC_FIG / "FigS1_text_similarity_heatmap.png": "FigS1_similarity_heatmap.png",
        SRC_FIG / "FigS1_text_similarity_heatmap.pdf": "FigS1_similarity_heatmap.pdf",
        SRC_FIG / "FigS2_text_similarity_pca.png": "FigS2_text_similarity_pca.png",
        SRC_FIG / "FigS2_text_similarity_pca.pdf": "FigS2_text_similarity_pca.pdf",
        SRC_REP: "report_text_similarity.md",
    }
    for src, dst in copies.items():
        if not src.exists():
            raise FileNotFoundError(f"{src} missing - run experiments/text_similarity_analysis.py")
        shutil.copy2(src, BUNDLE / dst)

    L = pd.read_csv(SRC_RES / "text_similarity_long.csv")
    s = json.loads((SRC_RES / "summary.json").read_text(encoding="utf-8"))

    # ---- sorted previews ------------------------------------------------
    def with_desc(df, side):
        df = df.copy()
        df[f"desc_{side}"] = df[f"text_{side}"].map(desc)
        df[f"family_{side}"] = df[f"text_{side}"].map(fam)
        return df

    top = L.nlargest(20, "similarity")
    top = with_desc(with_desc(top, "a"), "b")
    top[["text_a", "polarity_a", "family_a", "desc_a", "text_b", "polarity_b",
         "family_b", "desc_b", "similarity"]].to_csv(
        BUNDLE / "04_top20_most_similar_pairs.csv", index=False, encoding="utf-8-sig")

    bot = L.nsmallest(10, "similarity")
    bot = with_desc(with_desc(bot, "a"), "b")
    bot[["text_a", "polarity_a", "family_a", "desc_a", "text_b", "polarity_b",
         "family_b", "desc_b", "similarity"]].to_csv(
        BUNDLE / "05_top10_least_similar_pairs.csv", index=False, encoding="utf-8-sig")

    g = pd.DataFrame(s["per_text_mean_similarity"]).sort_values(
        "mean_sim_to_others", ascending=False)
    g["family"] = g["text_id"].map(fam)
    g["n_words"] = g["text_id"].map(nw)
    g["description"] = g["text_id"].map(desc)
    g[["text_id", "polarity", "family", "morphology_type", "n_words",
       "mean_sim_to_others", "max_sim", "argmax_id", "description"]
      if "morphology_type" in g.columns else
      ["text_id", "polarity", "family", "n_words", "mean_sim_to_others",
       "max_sim", "argmax_id", "description"]].to_csv(
        BUNDLE / "06_per_text_generality_ranking.csv", index=False, encoding="utf-8-sig")

    # ---- index README ---------------------------------------------------
    files = [
        ("01_similarity_matrix_112x112.csv", "112×112 余弦相似度矩阵（行/列均为 text_id）"),
        ("02_all_pairs_6216.csv", "全部 6,216 个无序文本对（含两侧极性、形态家族、相似度）"),
        ("03_nearest_neighbors_top5.csv", "每条文本的 Top-5 最近邻"),
        ("04_top20_most_similar_pairs.csv", "最相似的 20 对（附完整英文描述）"),
        ("05_top10_least_similar_pairs.csv", "最不相似的 10 对（附完整英文描述）"),
        ("06_per_text_generality_ranking.csv", "每条文本的“通用性”排名（与其余文本的平均相似度）"),
        ("07_summary.json", "全部统计量（分组均值、质心余弦、AUC、1-NN 同极性率等）"),
        ("FigS1_similarity_heatmap.png / .pdf", "热图：按极性与形态家族排序 + 同/跨极性分布"),
        ("FigS2_text_similarity_pca.png / .pdf", "112 条文本的 PCA 散点（按极性着色）"),
        ("report_text_similarity.md", "分析报告（方法、统计、最相似/最不相似文本对、解释）"),
    ]
    counts = s["pair_counts"]
    L_md = [
        "# 文本相似度结果汇总包（text_similarity_bundle）", "",
        "本文件夹把 **112 条 Codex 知识库文本两两之间的特征相似度**相关产物集中在一起，"
        "便于单独查看/外发，不依赖项目其他目录。", "",
        "## 数据来源", "",
        "- 文本：`data/manifests/text_manifest.csv` 中的 112 条（v0.1 80 + v0.2 32）；",
        "- 向量：冻结 **Qwen3-VL-Embedding-2B**，2048 维、L2 归一化，"
        "缓存于 `data/cached_embeddings/text_emb.npy`（与全部实验同一份）；",
        "- 相似度：余弦 `cos(t_i, t_j)`，共 112×112（对称，6,216 个无序对）。", "",
        "## 文件清单", "",
        md_table([[f, d] for f, d in files], ["文件", "内容"]), "",
        "## 关键统计", "",
        md_table([["文本数 / 无序配对数", f"{s['n_texts']} / {s['n_pairs']}"],
                  ["全体相似度 均值 / 最小 / 最大",
                   f"{fmt(s['overall']['mean'])} / {fmt(s['overall']['min'])} / "
                   f"{fmt(s['overall']['max'])}"],
                  ["正类—正类 / 负类—负类 / 正类—负类",
                   f"{fmt(s['positive_positive']['mean'])} / "
                   f"{fmt(s['negative_negative']['mean'])} / "
                   f"{fmt(s['positive_negative']['mean'])}"],
                  ["正负质心余弦 / 极性可分 AUC",
                   f"{fmt(s['polarity_centroid_cosine_pos_neg'])} / "
                   f"{fmt(s['polarity_separability_auc_pos_vs_neg'])}"],
                  ["1-NN 同极性比例", fmt(s["knn1_same_polarity_rate"], 3)],
                  ["相似度 >0.9 / >0.8 / <0.5 的对数",
                   f"{counts['gt_0.9']} / {counts['gt_0.8']} / {counts['lt_0.5']}"],
                  ["文本矩阵 Effective Rank", fmt(s["effective_rank"], 2)]],
                 ["指标", "值"]), "",
        "## 一句话结论", "",
        "112 条文本高度冗余（大量同义改写，最相似对 0.967），只有**正类**形成紧凑簇"
        "（0.747），负类内部（0.665）与正负跨极性（0.665）几乎相同；"
        "极性可被一个主导方向区分（AUC 0.996），但该方向几乎被所有文本共享（质心余弦 0.935），"
        "因此冻结空间对“极性”敏感、对“细粒度形态”不敏感。", "",
        "## 重新生成", "",
        "```powershell",
        "cd /root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-MSP",
        "& /root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/.venv/Scripts/python.exe experiments/text_similarity_analysis.py",
        "& /root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/.venv/Scripts/python.exe experiments/package_text_similarity.py",
        "```", "",
        "> 原始（权威）副本仍在 `results/text_similarity/`、`figures/FigS1|FigS2_*.png/pdf`、"
        "`reports/text_similarity_analysis.md`；本文件夹是它们的打包副本。",
    ]
    (BUNDLE / "README_索引.md").write_text("\n".join(L_md), encoding="utf-8")
    print("BUNDLE_OK", BUNDLE)


if __name__ == "__main__":
    main()
