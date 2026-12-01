# 文本相似度结果汇总包（text_similarity_bundle）

本文件夹把 **112 条 Codex 知识库文本两两之间的特征相似度**相关产物集中在一起，便于单独查看/外发，不依赖项目其他目录。

## 数据来源

- 文本：`data/manifests/text_manifest.csv` 中的 112 条（v0.1 80 + v0.2 32）；
- 向量：冻结 **Qwen3-VL-Embedding-2B**，2048 维、L2 归一化，缓存于 `data/cached_embeddings/text_emb.npy`（与全部实验同一份）；
- 相似度：余弦 `cos(t_i, t_j)`，共 112×112（对称，6,216 个无序对）。

## 文件清单

| 文件 | 内容 |
|---|---|
| 01_similarity_matrix_112x112.csv | 112×112 余弦相似度矩阵（行/列均为 text_id） |
| 02_all_pairs_6216.csv | 全部 6,216 个无序文本对（含两侧极性、形态家族、相似度） |
| 03_nearest_neighbors_top5.csv | 每条文本的 Top-5 最近邻 |
| 04_top20_most_similar_pairs.csv | 最相似的 20 对（附完整英文描述） |
| 05_top10_least_similar_pairs.csv | 最不相似的 10 对（附完整英文描述） |
| 06_per_text_generality_ranking.csv | 每条文本的“通用性”排名（与其余文本的平均相似度） |
| 07_summary.json | 全部统计量（分组均值、质心余弦、AUC、1-NN 同极性率等） |
| FigS1_similarity_heatmap.png / .pdf | 热图：按极性与形态家族排序 + 同/跨极性分布 |
| FigS2_text_similarity_pca.png / .pdf | 112 条文本的 PCA 散点（按极性着色） |
| report_text_similarity.md | 分析报告（方法、统计、最相似/最不相似文本对、解释） |

## 关键统计

| 指标 | 值 |
|---|---|
| 文本数 / 无序配对数 | 112 / 6216 |
| 全体相似度 均值 / 最小 / 最大 | 0.6607 / 0.2407 / 0.9671 |
| 正类—正类 / 负类—负类 / 正类—负类 | 0.7465 / 0.6651 / 0.6650 |
| 正负质心余弦 / 极性可分 AUC | 0.9348 / 0.9958 |
| 1-NN 同极性比例 | 0.786 |
| 相似度 >0.9 / >0.8 / <0.5 的对数 | 15 / 556 / 662 |
| 文本矩阵 Effective Rank | 85.76 |

## 一句话结论

112 条文本高度冗余（大量同义改写，最相似对 0.967），只有**正类**形成紧凑簇（0.747），负类内部（0.665）与正负跨极性（0.665）几乎相同；极性可被一个主导方向区分（AUC 0.996），但该方向几乎被所有文本共享（质心余弦 0.935），因此冻结空间对“极性”敏感、对“细粒度形态”不敏感。

## 重新生成

```powershell
cd D:\success\AuroraAlign-MSP
& D:\success\.venv\Scripts\python.exe experiments\text_similarity_analysis.py
& D:\success\.venv\Scripts\python.exe experiments\package_text_similarity.py
```

> 原始（权威）副本仍在 `results/text_similarity/`、`figures/FigS1|FigS2_*.png/pdf`、`reports/text_similarity_analysis.md`；本文件夹是它们的打包副本。