# Phase 1 — 候选几何 Oracle 与 Top-K 误差诊断

固定候选集 81,352 个（每图 224–230 个，尺度 small/medium/large）。Oracle 是**固定候选集内每图可达的最大 IoU**，不是 Recall 上限，也不参与任何筛选。

## 1. 全候选 Oracle（150 张正图）

| 指标 | 值 |
|---|---|
| 平均 Oracle IoU | 0.5980 |
| 中位 Oracle IoU | 0.5869 |
| Oracle ≥ 0.3 的图像比例 | 1.0000 |
| Oracle ≥ 0.5 的图像比例 | 0.8800 |
| Oracle ≥ 0.75 的图像比例 | 0.0600 |

## 2. Top-5 几何误差

| 方法 | Best IoU | 中心偏移/框对角 | 宽比 | 高比 | 长宽比误差 | 覆盖 GT 中心 |
|---|---|---|---|---|---|---|
| E0_frozen | 0.3484 | 0.3998 | 1.3393 | 1.3988 | 0.0702 | 0.8533 |
| E3_strong_D8 | 0.5050 | 0.1955 | 0.9758 | 1.0178 | 0.0702 | 0.9800 |

## 3. 失败类型

定义：hit = Best IoU@5 ≥ 0.5；B_ranking = 未命中但 Oracle ≥ 0.5（正确候选存在，排序失败）；A_geometry = 未命中且 0.3 ≤ Oracle < 0.5（候选位置大致正确但几何偏差）；C_coverage = Oracle < 0.3（候选集未覆盖目标）。

| 方法 | hit | A_geometry | B_ranking | C_coverage |
|---|---|---|---|---|
| E0_frozen | 32 | 18 | 100 | 0 |
| E3_strong_D8 | 68 | 18 | 64 | 0 |

## 4. Gate 1

失败类型以 **B** 为主。 正确候选已经存在，主要问题是排序——优先研究候选相关视觉差分与文本差分。

## 5. 产物

- `results/phase1/oracle_per_image.csv`、`top5_geometry.csv`、`failure_classification.csv`、`failure_summary.csv`、`summary.json`；
- `figures/F1_oracle_and_failure.png`。