# Data profile: <DataFrame>

**Shape:** 76 rows × 29 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `name` | categorical | 76 | 0 | 19 levels: clean(4), contrast_decrease_1(4), blur_2(4), blur_1(4), contrast_increase_3(4) +14 more; min_group_n=4 |
| `family` | categorical | 76 | 0 | 5 levels: brightness(24), contrast(24), noise(12), blur(12), clean(4); min_group_n=4 |
| `severity` | ordinal | 76 | 0 | 4 levels: 1(24), 2(24), 3(24), 0(4); min_group_n=4 |
| `direction` | categorical | 76 | 0 | 5 levels: decrease(24), increase(24), additive(12), gaussian(12), none(4); min_group_n=4 |
| `value` | continuous | 76 | 0 | mean=0.957, sd=0.76, range=[0, 3], skew=0.83 (moderately skewed); outliers=4 (IQR) |
| `condition` | categorical | 76 | 0 | 19 levels: clean(4), contrast_decrease_1(4), blur_2(4), blur_1(4), contrast_increase_3(4) +14 more; min_group_n=4 |
| `image_count` | ordinal | 76 | 0 | 1 levels: 1095(76); min_group_n=76 |
| `correct_count` | continuous | 76 | 0 | mean=775, sd=51.9, range=[669, 885], skew=0.15 (approximately symmetric) |
| `accuracy` | continuous | 76 | 0 | mean=0.708, sd=0.0474, range=[0.611, 0.808], skew=0.15 (approximately symmetric) |
| `macro_precision` | continuous | 76 | 0 | mean=0.713, sd=0.0459, range=[0.613, 0.808], skew=0.12 (approximately symmetric) |
| `macro_recall` | continuous | 76 | 0 | mean=0.715, sd=0.0482, range=[0.616, 0.816], skew=0.17 (approximately symmetric) |
| `macro_f1` | continuous | 76 | 0 | mean=0.705, sd=0.0481, range=[0.609, 0.807], skew=0.18 (approximately symmetric) |
| `confusion_matrix` | text | 76 | 0 |  |
| `negative_image_count` | ordinal | 76 | 0 | 1 levels: 460(76); min_group_n=76 |
| `negative_false_positive_count` | continuous | 76 | 0 | mean=110, sd=39.2, range=[41, 246], skew=0.88 (moderately skewed); outliers=3 (IQR) |
| `negative_classifier_fpr` | continuous | 76 | 0 | mean=0.24, sd=0.0852, range=[0.0891, 0.535], skew=0.88 (moderately skewed); outliers=3 (IQR) |
| `mean_true_class_probability` | continuous | 76 | 0 | mean=0.676, sd=0.0443, range=[0.6, 0.773], skew=0.43 (approximately symmetric) |
| `result_directory` | categorical | 76 | 0 | 4 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness(19), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\robustness(19), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness(19), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\robustness(19); min_group_n=19 |
| `cohort` | categorical | 76 | 0 | 2 levels: new_training(57), legacy_checkpoint(19); min_group_n=19 |
| `class_strategy` | categorical | 76 | 0 | 1 levels: fixed(76); min_group_n=76 |
| `checkpoint_path` | categorical | 76 | 0 | 4 levels: C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(19), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt(19), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(19), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0042\best.pt(19); min_group_n=19 |
| `checkpoint_id` | categorical | 76 | 0 | 4 levels: f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(19), 4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e(19), a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(19), aea747c0c8b9de76f1ae54d8c3ef45b6b09a98f79f5e6e8f2b51fb24e0503b78(19); min_group_n=19 |
| `checkpoint_variant` | categorical | 57 | 19 (25%) | 1 levels: spatial_channel(57); min_group_n=57 |
| `target_class` | boolean | 76 | 0 | 1 levels: 1(76); min_group_n=76 |
| `image_size` | ordinal | 76 | 0 | 1 levels: 440(76); min_group_n=76 |
| `input_signature` | categorical | 76 | 0 | 1 levels: 440(76); min_group_n=76 |
| `condition_config` | boolean | 0 | 76 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | categorical | 76 | 0 | 1 levels: paired frozen-model robustness(76); min_group_n=76 |
| `source_file` | categorical | 76 | 0 | 4 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness\classification_summary.csv(19), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\robustness\classification_summary.csv(19), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness\classification_summary.csv(19), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\robustness\classification_summary.csv(19); min_group_n=19 |

## Group structure
- Grouped by: `cohort`, `class_strategy`, `family`
- Number of groups: 10
- Group size: min=1, median=6, max=18
- **WARN**: at least one group has n<3 — statistics unreliable; must show all raw points.

## Correlations (Pearson, sorted by |r|)
- `negative_false_positive_count` ↔ `negative_classifier_fpr` : r = 1.000 (very strong)
- `correct_count` ↔ `accuracy` : r = 1.000 (very strong)
- `accuracy` ↔ `macro_f1` : r = 0.996 (very strong)
- `correct_count` ↔ `macro_f1` : r = 0.996 (very strong)
- `macro_precision` ↔ `macro_recall` : r = 0.992 (very strong)
- `macro_recall` ↔ `macro_f1` : r = 0.990 (very strong)
- `accuracy` ↔ `macro_recall` : r = 0.979 (very strong)
- `correct_count` ↔ `macro_recall` : r = 0.979 (very strong)
- `macro_precision` ↔ `macro_f1` : r = 0.976 (very strong)
- `correct_count` ↔ `macro_precision` : r = 0.972 (very strong)
- ... +26 more pairs

## Warnings
- 列 'name' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'family' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'severity' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'direction' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'condition' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_variant' 缺失率 25% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 分类 vs 连续，小样本（每组 n<10）→ **箱线图/小提琴图 + stripplot 叠加原始点**；**避免**只画均值柱状图，会掩盖分布。
- ≥3 个连续变量 → 相关性热力图（['value', 'correct_count', 'accuracy', 'macro_precision', 'macro_recall']）或 pairplot 散点矩阵
- 分类维度组合数 = 18483200（name, family, severity, direction, condition, image_count, negative_image_count, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, experiment, source_file 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。