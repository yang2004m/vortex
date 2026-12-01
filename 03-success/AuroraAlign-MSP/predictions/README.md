# Predictions

- `topk_predictions.csv`：每个方法/折/种子的 Top-K 后处理框与分数；
- `image_scores.csv`：每图拒检分数；
- 每图**全部候选**及逐候选相似度保存在 `results/phase4/predictions/<method>/fold*_seed*.csv`（含 `top_k_after_nms` 标记）。
