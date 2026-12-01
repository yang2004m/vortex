# 低秩差分度量学习（Phase 4）

## 1. 实现

- 度量：`M = I + Q diag(a) Q^T`，`Q^T Q = I`，`a = 0.95 tanh(θ)`，因此 `1+a ∈ [0.05, 1.95]`，条件数 ≤ 39；
- 初始化：训练折差分特征 PCA（`pca_diff`）、图文联合 PCA（`joint_diff`）、随机正交（`random_orth`）；
- 损失：候选 IoU 排序损失 + 语义对比 + 谱正则；未标注候选（IoU<0.1）按 ignore 处理；
- 融合：`s = s_base + λ z(D_i)`，λ 只在内层验证选择。

## 2. 数值检查

| 检查 | 结果 |
|---|---|
| θ 初始梯度范数 | 0.200412 |
| θ 初始梯度最大值 | 0.132858 |
| 初始条件数 | 1.000 |

梯度非零，避免了“双零初始化导致子空间不动”的缺陷（CSDM 已出现过该问题）。

## 3. 执行状态

**未执行训练**：Gate 2 未通过（见 `reports/statistical_analysis.md`）。按任务书停止规则，不投入复杂度量学习；代码、单元测试与初始化/梯度检查已完成。

## 4. 产物

- `src/models/low_rank_metric.py`、`src/losses/region_ranking.py`、`src/losses/contrastive.py`、`src/losses/metric_regularization.py`；
- `tests/test_core.py` 中的数值稳定性与零初始化梯度测试。