# Data profile: <DataFrame>

**Shape:** 38 rows × 29 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `name` | text | 38 | 0 |  |
| `family` | categorical | 38 | 0 | 5 levels: brightness(12), contrast(12), noise(6), blur(6), clean(2); min_group_n=2 |
| `severity` | ordinal | 38 | 0 | 4 levels: 1(12), 2(12), 3(12), 0(2); min_group_n=2 |
| `direction` | categorical | 38 | 0 | 5 levels: decrease(12), increase(12), additive(6), gaussian(6), none(2); min_group_n=2 |
| `value` | continuous | 38 | 0 | mean=0.957, sd=0.765, range=[0, 3], skew=0.81 (moderately skewed); outliers=2 (IQR) |
| `condition` | text | 38 | 0 |  |
| `image_count` | ordinal | 38 | 0 | 1 levels: 1095(38); min_group_n=38 |
| `correct_count` | continuous | 38 | 0 | mean=779, sd=44.8, range=[700, 858], skew=-0.05 (approximately symmetric) |
| `accuracy` | continuous | 38 | 0 | mean=0.712, sd=0.0409, range=[0.639, 0.784], skew=-0.05 (approximately symmetric) |
| `macro_precision` | continuous | 38 | 0 | mean=0.716, sd=0.0391, range=[0.642, 0.784], skew=-0.05 (approximately symmetric) |
| `macro_recall` | continuous | 38 | 0 | mean=0.718, sd=0.0421, range=[0.644, 0.792], skew=-0.04 (approximately symmetric) |
| `macro_f1` | continuous | 38 | 0 | mean=0.709, sd=0.042, range=[0.639, 0.782], skew=-0.03 (approximately symmetric) |
| `confusion_matrix` | text | 38 | 0 |  |
| `negative_image_count` | ordinal | 38 | 0 | 1 levels: 460(38); min_group_n=38 |
| `negative_false_positive_count` | continuous | 38 | 0 | mean=110, sd=39.5, range=[50, 246], skew=1.35 (highly skewed); outliers=2 (IQR) |
| `negative_classifier_fpr` | continuous | 38 | 0 | mean=0.238, sd=0.0858, range=[0.109, 0.535], skew=1.35 (highly skewed); outliers=2 (IQR) |
| `mean_true_class_probability` | continuous | 38 | 0 | mean=0.675, sd=0.0344, range=[0.612, 0.739], skew=0.13 (approximately symmetric) |
| `result_directory` | categorical | 38 | 0 | 2 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness(19), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness(19); min_group_n=19 |
| `cohort` | categorical | 38 | 0 | 2 levels: legacy_checkpoint(19), new_training(19); min_group_n=19 |
| `class_strategy` | categorical | 38 | 0 | 1 levels: fixed(38); min_group_n=38 |
| `checkpoint_path` | categorical | 38 | 0 | 2 levels: C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(19), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(19); min_group_n=19 |
| `checkpoint_id` | categorical | 38 | 0 | 2 levels: f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(19), a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(19); min_group_n=19 |
| `checkpoint_variant` | categorical | 19 | 19 (50%) | 1 levels: spatial_channel(19); min_group_n=19 |
| `target_class` | boolean | 38 | 0 | 1 levels: 1(38); min_group_n=38 |
| `image_size` | ordinal | 38 | 0 | 1 levels: 440(38); min_group_n=38 |
| `input_signature` | categorical | 38 | 0 | 1 levels: 440(38); min_group_n=38 |
| `condition_config` | boolean | 0 | 38 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | categorical | 38 | 0 | 1 levels: paired frozen-model robustness(38); min_group_n=38 |
| `source_file` | categorical | 38 | 0 | 2 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness\classification_summary.csv(19), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness\classification_summary.csv(19); min_group_n=19 |

## Group structure
- Grouped by: `cohort`, `class_strategy`, `family`
- Number of groups: 10
- Group size: min=1, median=3, max=6
- **WARN**: at least one group has n<3 — statistics unreliable; must show all raw points.

## Correlations (Pearson, sorted by |r|)
- `negative_false_positive_count` ↔ `negative_classifier_fpr` : r = 1.000 (very strong)
- `correct_count` ↔ `accuracy` : r = 1.000 (very strong)
- `accuracy` ↔ `macro_f1` : r = 0.992 (very strong)
- `correct_count` ↔ `macro_f1` : r = 0.992 (very strong)
- `macro_precision` ↔ `macro_recall` : r = 0.988 (very strong)
- `macro_recall` ↔ `macro_f1` : r = 0.988 (very strong)
- `macro_precision` ↔ `macro_f1` : r = 0.971 (very strong)
- `correct_count` ↔ `macro_recall` : r = 0.969 (very strong)
- `accuracy` ↔ `macro_recall` : r = 0.969 (very strong)
- `accuracy` ↔ `macro_precision` : r = 0.966 (very strong)
- ... +26 more pairs

## Warnings
- 列 'family' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'severity' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'direction' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_variant' 缺失率 50% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 分类 vs 连续，小样本（每组 n<10）→ **箱线图/小提琴图 + stripplot 叠加原始点**；**避免**只画均值柱状图，会掩盖分布。
- ≥3 个连续变量 → 相关性热力图（['value', 'correct_count', 'accuracy', 'macro_precision', 'macro_recall']）或 pairplot 散点矩阵
- 分类维度组合数 = 3200（family, severity, direction, image_count, negative_image_count, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, experiment, source_file 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- negative_false_positive_count 高度偏态（skew=1.35）→ 考虑对数变换或小提琴图代替均值柱图
- negative_classifier_fpr 高度偏态（skew=1.35）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。