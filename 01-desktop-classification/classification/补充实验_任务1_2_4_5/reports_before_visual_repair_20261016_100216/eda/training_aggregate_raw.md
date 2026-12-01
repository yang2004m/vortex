# Data profile: <DataFrame>

**Shape:** 8 rows × 32 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `variant` | text | 8 | 0 |  |
| `checkpoint_kind` | categorical | 8 | 0 | 2 levels: best(4), final(4); min_group_n=4 |
| `n_seeds` | ordinal | 8 | 0 | 1 levels: 3(8); min_group_n=8 |
| `seeds` | categorical | 8 | 0 | 1 levels: 26;42;2026(8); min_group_n=8 |
| `accuracy_mean` | continuous | 8 | 0 | mean=0.736, sd=0.0682, range=[0.615, 0.79], skew=-0.84 (moderately skewed); outliers=1 (IQR) |
| `accuracy_std` | continuous | 8 | 0 | mean=0.0443, sd=0.0225, range=[0.0208, 0.0835], skew=0.42 (approximately symmetric) |
| `precision_mean` | continuous | 8 | 0 | mean=0.83, sd=0.0531, range=[0.726, 0.867], skew=-1.00 (moderately skewed); outliers=1 (IQR) |
| `precision_std` | continuous | 8 | 0 | mean=0.0337, sd=0.0255, range=[0.00594, 0.0836], skew=0.68 (moderately skewed) |
| `recall_mean` | continuous | 8 | 0 | mean=0.682, sd=0.0929, range=[0.476, 0.761], skew=-1.25 (highly skewed); outliers=1 (IQR) |
| `recall_std` | continuous | 8 | 0 | mean=0.0667, sd=0.0384, range=[0.0409, 0.156], skew=1.43 (highly skewed); outliers=1 (IQR) |
| `f1_mean` | continuous | 8 | 0 | mean=0.745, sd=0.0798, range=[0.58, 0.808], skew=-1.07 (highly skewed); outliers=1 (IQR) |
| `f1_std` | continuous | 8 | 0 | mean=0.0507, sd=0.0347, range=[0.0241, 0.13], skew=1.34 (highly skewed); outliers=1 (IQR) |
| `macro_f1_mean` | continuous | 8 | 0 | mean=0.733, sd=0.0699, range=[0.61, 0.788], skew=-0.85 (moderately skewed); outliers=1 (IQR) |
| `macro_f1_std` | continuous | 8 | 0 | mean=0.0452, sd=0.0247, range=[0.0201, 0.0886], skew=0.47 (approximately symmetric) |
| `balanced_accuracy_mean` | continuous | 8 | 0 | mean=0.746, sd=0.0649, range=[0.642, 0.796], skew=-0.83 (moderately skewed); outliers=2 (IQR) |
| `balanced_accuracy_std` | continuous | 8 | 0 | mean=0.042, sd=0.0226, range=[0.0172, 0.0724], skew=0.20 (approximately symmetric) |
| `roc_auc_mean` | continuous | 8 | 0 | mean=0.808, sd=0.0704, range=[0.693, 0.861], skew=-0.86 (moderately skewed); outliers=2 (IQR) |
| `roc_auc_std` | continuous | 8 | 0 | mean=0.0448, sd=0.0248, range=[0.0209, 0.0839], skew=0.63 (moderately skewed) |
| `loss_mean` | continuous | 8 | 0 | mean=0.552, sd=0.0309, range=[0.516, 0.599], skew=0.47 (approximately symmetric) |
| `loss_std` | continuous | 8 | 0 | mean=0.0256, sd=0.00998, range=[0.0155, 0.0397], skew=0.37 (approximately symmetric) |
| `result_directory` | categorical | 8 | 0 | 1 levels: D:\CodexExperiments\classification\20261014_tasks1245\training(8); min_group_n=8 |
| `cohort` | categorical | 8 | 0 | 1 levels: new_training(8); min_group_n=8 |
| `class_strategy` | categorical | 8 | 0 | 1 levels: not_applicable(8); min_group_n=8 |
| `checkpoint_path` | datetime | 8 | 0 | ? → ? |
| `checkpoint_id` | categorical | 8 | 0 | 1 levels: unknown(8); min_group_n=8 |
| `checkpoint_variant` | datetime | 0 | 8 (100%) | ? → ? |
| `target_class` | boolean | 0 | 8 (100%) | 0 levels: ; min_group_n=0 |
| `image_size` | boolean | 0 | 8 (100%) | 0 levels: ; min_group_n=0 |
| `input_signature` | categorical | 8 | 0 | 1 levels: null(8); min_group_n=8 |
| `condition_config` | boolean | 0 | 8 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | datetime | 8 | 0 | ? → ? |
| `source_file` | categorical | 8 | 0 | 1 levels: D:\CodexExperiments\classification\20261014_tasks1245\training\aggregate_metrics.csv(8); min_group_n=8 |

## Group structure
- Grouped by: `variant`, `checkpoint_kind`, `cohort`
- Number of groups: 8
- Group size: min=1, median=1, max=1
- **WARN**: at least one group has n<3 — statistics unreliable; must show all raw points.

## Correlations (Pearson, sorted by |r|)
- `accuracy_mean` ↔ `macro_f1_mean` : r = 1.000 (very strong)
- `balanced_accuracy_mean` ↔ `roc_auc_mean` : r = 0.998 (very strong)
- `accuracy_std` ↔ `macro_f1_std` : r = 0.998 (very strong)
- `macro_f1_mean` ↔ `balanced_accuracy_mean` : r = 0.996 (very strong)
- `accuracy_mean` ↔ `balanced_accuracy_mean` : r = 0.995 (very strong)
- `macro_f1_mean` ↔ `roc_auc_mean` : r = 0.991 (very strong)
- `accuracy_mean` ↔ `roc_auc_mean` : r = 0.990 (very strong)
- `balanced_accuracy_mean` ↔ `roc_auc_std` : r = -0.988 (very strong)
- `recall_std` ↔ `f1_std` : r = 0.987 (very strong)
- `recall_mean` ↔ `f1_mean` : r = 0.987 (very strong)
- ... +110 more pairs

## Warnings
- 列 'checkpoint_kind' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'n_seeds' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'seeds' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'result_directory' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'cohort' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'class_strategy' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_id' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_variant' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'target_class' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'image_size' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'input_signature' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'source_file' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。

## Chart suggestions (preliminary)
- 时间序列存在：用折线图 (checkpoint_path 作 x 轴，accuracy_mean/accuracy_std 作 y 轴) + 误差带
- 分类 vs 连续，小样本（每组 n<10）→ **箱线图/小提琴图 + stripplot 叠加原始点**；**避免**只画均值柱状图，会掩盖分布。
- ≥3 个连续变量 → 相关性热力图（['accuracy_mean', 'accuracy_std', 'precision_mean', 'precision_std', 'recall_mean']）或 pairplot 散点矩阵
- recall_mean 高度偏态（skew=-1.25）→ 考虑对数变换或小提琴图代替均值柱图
- recall_std 高度偏态（skew=1.43）→ 考虑对数变换或小提琴图代替均值柱图
- f1_mean 高度偏态（skew=-1.07）→ 考虑对数变换或小提琴图代替均值柱图
- f1_std 高度偏态（skew=1.34）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。