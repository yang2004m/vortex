# Data profile: <DataFrame>

**Shape:** 24 rows × 23 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `samples` | ordinal | 24 | 0 | 1 levels: 1095(24); min_group_n=24 |
| `correct` | continuous | 24 | 0 | mean=805, sd=84.2, range=[603, 893], skew=-1.05 (highly skewed); outliers=1 (IQR) |
| `accuracy` | continuous | 24 | 0 | mean=0.736, sd=0.0769, range=[0.551, 0.816], skew=-1.05 (highly skewed); outliers=1 (IQR) |
| `precision` | continuous | 24 | 0 | mean=0.83, sd=0.0613, range=[0.645, 0.888], skew=-1.46 (highly skewed); outliers=1 (IQR) |
| `recall` | continuous | 24 | 0 | mean=0.682, sd=0.109, range=[0.332, 0.802], skew=-1.65 (highly skewed); outliers=2 (IQR) |
| `f1` | continuous | 24 | 0 | mean=0.745, sd=0.0913, range=[0.462, 0.834], skew=-1.55 (highly skewed); outliers=2 (IQR) |
| `macro_f1` | continuous | 24 | 0 | mean=0.733, sd=0.0791, range=[0.538, 0.813], skew=-1.12 (highly skewed); outliers=3 (IQR) |
| `balanced_accuracy` | continuous | 24 | 0 | mean=0.746, sd=0.0734, range=[0.582, 0.818], skew=-1.05 (highly skewed); outliers=2 (IQR) |
| `confusion_matrix` | text | 24 | 0 |  |
| `roc_auc` | continuous | 24 | 0 | mean=0.808, sd=0.0794, range=[0.633, 0.884], skew=-1.17 (highly skewed); outliers=4 (IQR) |
| `loss` | continuous | 24 | 0 | mean=0.552, sd=0.0372, range=[0.5, 0.626], skew=0.68 (moderately skewed); outliers=1 (IQR) |
| `variant` | categorical | 24 | 0 | 4 levels: channel_only(6), parallel_spatial_channel(6), spatial_channel(6), spatial_only(6); min_group_n=6 |
| `seed` | ordinal | 24 | 0 | 3 levels: 26(8), 42(8), 2026(8); min_group_n=8 |
| `checkpoint_epoch` | continuous | 24 | 0 | mean=94.5, sd=8.25, range=[70, 100], skew=-1.51 (highly skewed); outliers=2 (IQR) |
| `checkpoint_sha256` | text | 24 | 0 |  |
| `strict_reload` | boolean | 24 | 0 | 1 levels: True(24); min_group_n=24 |
| `checkpoint_kind` | categorical | 24 | 0 | 2 levels: best(12), final(12); min_group_n=12 |
| `cohort` | categorical | 24 | 0 | 1 levels: new_training(24); min_group_n=24 |
| `class_strategy` | categorical | 24 | 0 | 1 levels: not_applicable(24); min_group_n=24 |
| `run_status` | categorical | 24 | 0 | 1 levels: completed(24); min_group_n=24 |
| `source_file` | text | 24 | 0 |  |
| `result_directory` | text | 24 | 0 |  |
| `verification_rejection` | boolean | 0 | 24 (100%) | 0 levels: ; min_group_n=0 |

## Group structure
- Grouped by: `variant`, `checkpoint_kind`, `cohort`
- Number of groups: 8
- Group size: min=3, median=3, max=3
- **WARN**: at least one group has n<10 — use box/violin + stripplot rather than mean-only bar chart.

## Correlations (Pearson, sorted by |r|)
- `correct` ↔ `accuracy` : r = 1.000 (very strong)
- `correct` ↔ `macro_f1` : r = 0.999 (very strong)
- `accuracy` ↔ `macro_f1` : r = 0.999 (very strong)
- `macro_f1` ↔ `balanced_accuracy` : r = 0.994 (very strong)
- `balanced_accuracy` ↔ `roc_auc` : r = 0.993 (very strong)
- `accuracy` ↔ `balanced_accuracy` : r = 0.993 (very strong)
- `correct` ↔ `balanced_accuracy` : r = 0.993 (very strong)
- `macro_f1` ↔ `roc_auc` : r = 0.989 (very strong)
- `accuracy` ↔ `roc_auc` : r = 0.987 (very strong)
- `correct` ↔ `roc_auc` : r = 0.987 (very strong)
- ... +35 more pairs

## Warnings
- 列 'variant' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'seed' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'verification_rejection' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 分类 vs 连续，小样本（每组 n<10）→ **箱线图/小提琴图 + stripplot 叠加原始点**；**避免**只画均值柱状图，会掩盖分布。
- ≥3 个连续变量 → 相关性热力图（['correct', 'accuracy', 'precision', 'recall', 'f1']）或 pairplot 散点矩阵
- 分类维度组合数 = 24（samples, variant, seed, strict_reload, checkpoint_kind, cohort, class_strategy, run_status, verification_rejection 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- correct 高度偏态（skew=-1.05）→ 考虑对数变换或小提琴图代替均值柱图
- accuracy 高度偏态（skew=-1.05）→ 考虑对数变换或小提琴图代替均值柱图
- precision 高度偏态（skew=-1.46）→ 考虑对数变换或小提琴图代替均值柱图
- recall 高度偏态（skew=-1.65）→ 考虑对数变换或小提琴图代替均值柱图
- f1 高度偏态（skew=-1.55）→ 考虑对数变换或小提琴图代替均值柱图
- macro_f1 高度偏态（skew=-1.12）→ 考虑对数变换或小提琴图代替均值柱图
- balanced_accuracy 高度偏态（skew=-1.05）→ 考虑对数变换或小提琴图代替均值柱图
- roc_auc 高度偏态（skew=-1.17）→ 考虑对数变换或小提琴图代替均值柱图
- checkpoint_epoch 高度偏态（skew=-1.51）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。