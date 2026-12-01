# Data profile: <DataFrame>

**Shape:** 152 rows × 41 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `name` | categorical | 152 | 0 | 19 levels: clean(8), contrast_decrease_1(8), blur_2(8), blur_1(8), contrast_increase_3(8) +14 more; min_group_n=8 |
| `family` | categorical | 152 | 0 | 5 levels: brightness(48), contrast(48), noise(24), blur(24), clean(8); min_group_n=8 |
| `severity` | ordinal | 152 | 0 | 4 levels: 1(48), 2(48), 3(48), 0(8); min_group_n=8 |
| `direction` | categorical | 152 | 0 | 5 levels: decrease(48), increase(48), additive(24), gaussian(24), none(8); min_group_n=8 |
| `value` | continuous | 152 | 0 | mean=0.957, sd=0.758, range=[0, 3], skew=0.84 (moderately skewed); outliers=8 (IQR) |
| `map` | categorical | 152 | 0 | 4 levels: M0_SAF_only(38), M1_SA_x_SAF(38), M2_PSA_only(38), M3_PSA_x_SAF(38); min_group_n=38 |
| `heatmap_threshold` | continuous | 152 | 0 | mean=0.2, sd=2.78e-17, range=[0.2, 0.2], skew=0.99 (moderately skewed) |
| `iou_threshold` | continuous | 152 | 0 | mean=0.5, sd=0, range=[0.5, 0.5], skew=0.00 (approximately symmetric) |
| `image_count` | ordinal | 152 | 0 | 1 levels: 39(152); min_group_n=152 |
| `tp` | continuous | 152 | 0 | mean=4.62, sd=4.1, range=[0, 15], skew=0.55 (moderately skewed) |
| `fp` | continuous | 152 | 0 | mean=132, sd=56.3, range=[26, 257], skew=0.14 (approximately symmetric) |
| `fn` | continuous | 152 | 0 | mean=40.4, sd=4.1, range=[30, 45], skew=-0.55 (moderately skewed) |
| `gt_count` | ordinal | 152 | 0 | 1 levels: 45(152); min_group_n=152 |
| `prediction_count` | continuous | 152 | 0 | mean=137, sd=58.4, range=[26, 264], skew=0.06 (approximately symmetric) |
| `precision` | continuous | 152 | 0 | mean=0.0303, sd=0.027, range=[0, 0.101], skew=0.60 (moderately skewed) |
| `recall` | continuous | 152 | 0 | mean=0.103, sd=0.0911, range=[0, 0.333], skew=0.55 (moderately skewed) |
| `f1` | continuous | 152 | 0 | mean=0.046, sd=0.041, range=[0, 0.152], skew=0.61 (moderately skewed) |
| `classifier_gated_tp` | continuous | 152 | 0 | mean=3.5, sd=2.77, range=[0, 10], skew=0.18 (approximately symmetric) |
| `classifier_gated_fp` | continuous | 152 | 0 | mean=88.3, sd=44.4, range=[14, 207], skew=-0.04 (approximately symmetric) |
| `classifier_gated_fn` | continuous | 152 | 0 | mean=41.5, sd=2.77, range=[35, 45], skew=-0.18 (approximately symmetric) |
| `classifier_gated_precision` | continuous | 152 | 0 | mean=0.0333, sd=0.0279, range=[0, 0.11], skew=0.48 (approximately symmetric) |
| `classifier_gated_recall` | continuous | 152 | 0 | mean=0.0778, sd=0.0615, range=[0, 0.222], skew=0.18 (approximately symmetric) |
| `classifier_gated_f1` | continuous | 152 | 0 | mean=0.0456, sd=0.0366, range=[0, 0.137], skew=0.31 (approximately symmetric) |
| `negative_image_count` | boolean | 152 | 0 | 1 levels: 0(152); min_group_n=152 |
| `negative_image_with_predictions` | boolean | 152 | 0 | 1 levels: 0(152); min_group_n=152 |
| `negative_map_false_positive_rate` | boolean | 0 | 152 (100%) | 0 levels: ; min_group_n=0 |
| `mean_fp_per_negative_image` | boolean | 0 | 152 (100%) | 0 levels: ; min_group_n=0 |
| `negative_classifier_fpr` | boolean | 0 | 152 (100%) | 0 levels: ; min_group_n=0 |
| `negative_gated_map_false_positive_rate` | boolean | 0 | 152 (100%) | 0 levels: ; min_group_n=0 |
| `result_directory` | categorical | 152 | 0 | 2 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness(76), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness(76); min_group_n=76 |
| `cohort` | categorical | 152 | 0 | 2 levels: legacy_checkpoint(76), new_training(76); min_group_n=76 |
| `class_strategy` | categorical | 152 | 0 | 1 levels: fixed(152); min_group_n=152 |
| `checkpoint_path` | categorical | 152 | 0 | 2 levels: C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(76), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(76); min_group_n=76 |
| `checkpoint_id` | categorical | 152 | 0 | 2 levels: f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(76), a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(76); min_group_n=76 |
| `checkpoint_variant` | categorical | 76 | 76 (50%) | 1 levels: spatial_channel(76); min_group_n=76 |
| `target_class` | boolean | 152 | 0 | 1 levels: 1(152); min_group_n=152 |
| `image_size` | ordinal | 152 | 0 | 1 levels: 440(152); min_group_n=152 |
| `input_signature` | categorical | 152 | 0 | 1 levels: 440(152); min_group_n=152 |
| `condition_config` | boolean | 0 | 152 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | categorical | 152 | 0 | 1 levels: paired frozen-model robustness(152); min_group_n=152 |
| `source_file` | categorical | 152 | 0 | 2 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness\localization_summary.csv(76), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness\localization_summary.csv(76); min_group_n=76 |

## Group structure
- Grouped by: `cohort`, `class_strategy`, `map`
- Number of groups: 8
- Group size: min=19, median=19, max=19

## Correlations (Pearson, sorted by |r|)
- `value` ↔ `heatmap_threshold` : r = nan (very strong)
- `value` ↔ `iou_threshold` : r = nan (very strong)
- `classifier_gated_tp` ↔ `classifier_gated_fn` : r = -1.000 (very strong)
- `fn` ↔ `recall` : r = -1.000 (very strong)
- `classifier_gated_tp` ↔ `classifier_gated_recall` : r = 1.000 (very strong)
- `classifier_gated_fn` ↔ `classifier_gated_recall` : r = -1.000 (very strong)
- `precision` ↔ `f1` : r = 0.994 (very strong)
- `classifier_gated_precision` ↔ `classifier_gated_f1` : r = 0.982 (very strong)
- `fn` ↔ `f1` : r = -0.966 (very strong)
- `recall` ↔ `f1` : r = 0.966 (very strong)
- ... +110 more pairs

## Warnings
- 列 'name' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'family' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'severity' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'direction' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'negative_map_false_positive_rate' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'mean_fp_per_negative_image' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'negative_classifier_fpr' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'negative_gated_map_false_positive_rate' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'checkpoint_variant' 缺失率 50% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['value', 'heatmap_threshold', 'iou_threshold', 'tp', 'fp']）或 pairplot 散点矩阵
- 分类维度组合数 = 243200（name, family, severity, direction, map, image_count, gt_count, negative_image_count, negative_image_with_predictions, negative_map_false_positive_rate, mean_fp_per_negative_image, negative_classifier_fpr, negative_gated_map_false_positive_rate, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, experiment, source_file 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。