# Data profile: <DataFrame>

**Shape:** 304 rows × 41 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `name` | categorical | 304 | 0 | 19 levels: clean(16), contrast_decrease_1(16), blur_2(16), blur_1(16), contrast_increase_3(16) +14 more; min_group_n=16 |
| `family` | categorical | 304 | 0 | 5 levels: brightness(96), contrast(96), noise(48), blur(48), clean(16); min_group_n=16 |
| `severity` | ordinal | 304 | 0 | 4 levels: 1(96), 2(96), 3(96), 0(16); min_group_n=16 |
| `direction` | categorical | 304 | 0 | 5 levels: decrease(96), increase(96), additive(48), gaussian(48), none(16); min_group_n=16 |
| `value` | continuous | 304 | 0 | mean=0.957, sd=0.757, range=[0, 3], skew=0.84 (moderately skewed); outliers=16 (IQR) |
| `map` | categorical | 304 | 0 | 4 levels: M0_SAF_only(76), M1_SA_x_SAF(76), M2_PSA_only(76), M3_PSA_x_SAF(76); min_group_n=76 |
| `heatmap_threshold` | continuous | 304 | 0 | mean=0.2, sd=2.78e-17, range=[0.2, 0.2], skew=1.00 (moderately skewed) |
| `iou_threshold` | continuous | 304 | 0 | mean=0.5, sd=0, range=[0.5, 0.5], skew=0.00 (approximately symmetric) |
| `image_count` | ordinal | 304 | 0 | 1 levels: 39(304); min_group_n=304 |
| `tp` | continuous | 304 | 0 | mean=3.99, sd=3.79, range=[0, 15], skew=0.77 (moderately skewed) |
| `fp` | continuous | 304 | 0 | mean=127, sd=48.3, range=[26, 257], skew=0.23 (approximately symmetric); outliers=4 (IQR) |
| `fn` | continuous | 304 | 0 | mean=41, sd=3.79, range=[30, 45], skew=-0.77 (moderately skewed) |
| `gt_count` | ordinal | 304 | 0 | 1 levels: 45(304); min_group_n=304 |
| `prediction_count` | continuous | 304 | 0 | mean=131, sd=50.4, range=[26, 264], skew=0.17 (approximately symmetric); outliers=3 (IQR) |
| `precision` | continuous | 304 | 0 | mean=0.0269, sd=0.0246, range=[0, 0.101], skew=0.71 (moderately skewed) |
| `recall` | continuous | 304 | 0 | mean=0.0887, sd=0.0842, range=[0, 0.333], skew=0.77 (moderately skewed); outliers=1 (IQR) |
| `f1` | continuous | 304 | 0 | mean=0.0407, sd=0.0374, range=[0, 0.152], skew=0.73 (moderately skewed) |
| `classifier_gated_tp` | continuous | 304 | 0 | mean=2.91, sd=2.49, range=[0, 10], skew=0.47 (approximately symmetric) |
| `classifier_gated_fp` | continuous | 304 | 0 | mean=79.8, sd=40.8, range=[7, 207], skew=0.18 (approximately symmetric) |
| `classifier_gated_fn` | continuous | 304 | 0 | mean=42.1, sd=2.49, range=[35, 45], skew=-0.47 (approximately symmetric) |
| `classifier_gated_precision` | continuous | 304 | 0 | mean=0.0308, sd=0.0269, range=[0, 0.11], skew=0.63 (moderately skewed) |
| `classifier_gated_recall` | continuous | 304 | 0 | mean=0.0647, sd=0.0554, range=[0, 0.222], skew=0.47 (approximately symmetric) |
| `classifier_gated_f1` | continuous | 304 | 0 | mean=0.0405, sd=0.0342, range=[0, 0.137], skew=0.44 (approximately symmetric) |
| `negative_image_count` | boolean | 304 | 0 | 1 levels: 0(304); min_group_n=304 |
| `negative_image_with_predictions` | boolean | 304 | 0 | 1 levels: 0(304); min_group_n=304 |
| `negative_map_false_positive_rate` | boolean | 0 | 304 (100%) | 0 levels: ; min_group_n=0 |
| `mean_fp_per_negative_image` | boolean | 0 | 304 (100%) | 0 levels: ; min_group_n=0 |
| `negative_classifier_fpr` | boolean | 0 | 304 (100%) | 0 levels: ; min_group_n=0 |
| `negative_gated_map_false_positive_rate` | boolean | 0 | 304 (100%) | 0 levels: ; min_group_n=0 |
| `result_directory` | categorical | 304 | 0 | 4 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness(76), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\robustness(76), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness(76), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\robustness(76); min_group_n=76 |
| `cohort` | categorical | 304 | 0 | 2 levels: new_training(228), legacy_checkpoint(76); min_group_n=76 |
| `class_strategy` | categorical | 304 | 0 | 1 levels: fixed(304); min_group_n=304 |
| `checkpoint_path` | categorical | 304 | 0 | 4 levels: C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(76), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt(76), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(76), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0042\best.pt(76); min_group_n=76 |
| `checkpoint_id` | categorical | 304 | 0 | 4 levels: f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(76), 4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e(76), a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(76), aea747c0c8b9de76f1ae54d8c3ef45b6b09a98f79f5e6e8f2b51fb24e0503b78(76); min_group_n=76 |
| `checkpoint_variant` | categorical | 228 | 76 (25%) | 1 levels: spatial_channel(228); min_group_n=228 |
| `target_class` | boolean | 304 | 0 | 1 levels: 1(304); min_group_n=304 |
| `image_size` | ordinal | 304 | 0 | 1 levels: 440(304); min_group_n=304 |
| `input_signature` | categorical | 304 | 0 | 1 levels: 440(304); min_group_n=304 |
| `condition_config` | boolean | 0 | 304 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | categorical | 304 | 0 | 1 levels: paired frozen-model robustness(304); min_group_n=304 |
| `source_file` | categorical | 304 | 0 | 4 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness\localization_summary.csv(76), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\robustness\localization_summary.csv(76), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness\localization_summary.csv(76), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\robustness\localization_summary.csv(76); min_group_n=76 |

## Group structure
- Grouped by: `cohort`, `class_strategy`, `map`
- Number of groups: 8
- Group size: min=19, median=38, max=57

## Correlations (Pearson, sorted by |r|)
- `value` ↔ `heatmap_threshold` : r = nan (very strong)
- `value` ↔ `iou_threshold` : r = nan (very strong)
- `classifier_gated_tp` ↔ `classifier_gated_fn` : r = -1.000 (very strong)
- `classifier_gated_fn` ↔ `classifier_gated_recall` : r = -1.000 (very strong)
- `classifier_gated_tp` ↔ `classifier_gated_recall` : r = 1.000 (very strong)
- `fn` ↔ `recall` : r = -1.000 (very strong)
- `precision` ↔ `f1` : r = 0.995 (very strong)
- `classifier_gated_precision` ↔ `classifier_gated_f1` : r = 0.977 (very strong)
- `recall` ↔ `f1` : r = 0.969 (very strong)
- `fn` ↔ `f1` : r = -0.969 (very strong)
- ... +110 more pairs

## Warnings
- 列 'negative_map_false_positive_rate' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'mean_fp_per_negative_image' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'negative_classifier_fpr' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'negative_gated_map_false_positive_rate' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'checkpoint_variant' 缺失率 25% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['value', 'heatmap_threshold', 'iou_threshold', 'tp', 'fp']）或 pairplot 散点矩阵
- 分类维度组合数 = 3891200（name, family, severity, direction, map, image_count, gt_count, negative_image_count, negative_image_with_predictions, negative_map_false_positive_rate, mean_fp_per_negative_image, negative_classifier_fpr, negative_gated_map_false_positive_rate, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, experiment, source_file 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。