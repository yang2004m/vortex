# Data profile: <DataFrame>

**Shape:** 36 rows × 36 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `map` | categorical | 36 | 0 | 4 levels: M0_SAF_only(9), M1_SA_x_SAF(9), M2_PSA_only(9), M3_PSA_x_SAF(9); min_group_n=9 |
| `heatmap_threshold` | continuous | 36 | 0 | mean=0.2, sd=2.81e-17, range=[0.2, 0.2], skew=-0.96 (moderately skewed) |
| `iou_threshold` | continuous | 36 | 0 | mean=0.5, sd=0, range=[0.5, 0.5], skew=0.00 (approximately symmetric) |
| `image_count` | ordinal | 36 | 0 | 2 levels: 39(20), 40(16); min_group_n=16 |
| `tp` | continuous | 36 | 0 | mean=2.86, sd=4.56, range=[0, 15], skew=1.49 (highly skewed); outliers=4 (IQR) |
| `fp` | continuous | 36 | 0 | mean=138, sd=68.5, range=[37, 333], skew=0.86 (moderately skewed); outliers=2 (IQR) |
| `fn` | continuous | 36 | 0 | mean=22.1, sd=20.4, range=[0, 45], skew=-0.12 (approximately symmetric) |
| `gt_count` | ordinal | 36 | 0 | 2 levels: 45(20), 0(16); min_group_n=16 |
| `prediction_count` | continuous | 36 | 0 | mean=141, sd=69.3, range=[37, 333], skew=0.74 (moderately skewed); outliers=2 (IQR) |
| `precision` | continuous | 36 | 0 | mean=0.0181, sd=0.0286, range=[0, 0.0955], skew=1.50 (highly skewed); outliers=2 (IQR) |
| `recall` | continuous | 36 | 0 | mean=0.0636, sd=0.101, range=[0, 0.333], skew=1.49 (highly skewed); outliers=5 (IQR) |
| `f1` | continuous | 36 | 0 | mean=0.028, sd=0.0445, range=[0, 0.149], skew=1.51 (highly skewed); outliers=3 (IQR) |
| `classifier_gated_tp` | ordinal | 36 | 0 | 7 levels: 0(21), 4(5), 6(3), 10(2), 3(2) +2 more; min_group_n=1 |
| `classifier_gated_fp` | continuous | 36 | 0 | mean=61.1, sd=38, range=[9, 146], skew=0.68 (moderately skewed) |
| `classifier_gated_fn` | continuous | 36 | 0 | mean=22.9, sd=20.9, range=[0, 45], skew=-0.18 (approximately symmetric) |
| `classifier_gated_precision` | continuous | 36 | 0 | mean=0.0202, sd=0.03, range=[0, 0.099], skew=1.30 (highly skewed); outliers=2 (IQR) |
| `classifier_gated_recall` | continuous | 36 | 0 | mean=0.0457, sd=0.0672, range=[0, 0.222], skew=1.26 (highly skewed); outliers=2 (IQR) |
| `classifier_gated_f1` | continuous | 36 | 0 | mean=0.0277, sd=0.0411, range=[0, 0.137], skew=1.31 (highly skewed); outliers=2 (IQR) |
| `negative_image_count` | ordinal | 36 | 0 | 2 levels: 0(20), 40(16); min_group_n=16 |
| `negative_image_with_predictions` | ordinal | 36 | 0 | 6 levels: 0(20), 40(4), 34(3), 14(3), 26(3) +1 more; min_group_n=3 |
| `negative_map_false_positive_rate` | continuous | 16 | 20 (56%) | mean=0.747, sd=0.231, range=[0.35, 1], skew=-0.62 (moderately skewed) |
| `mean_fp_per_negative_image` | continuous | 16 | 20 (56%) | mean=3.62, sd=2.26, range=[1.07, 8.32], skew=0.64 (moderately skewed) |
| `negative_classifier_fpr` | continuous | 16 | 20 (56%) | mean=0.162, sd=0.0428, range=[0.125, 0.225], skew=0.45 (approximately symmetric) |
| `negative_gated_map_false_positive_rate` | continuous | 16 | 20 (56%) | mean=0.162, sd=0.0428, range=[0.125, 0.225], skew=0.45 (approximately symmetric) |
| `result_directory` | categorical | 36 | 0 | 9 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\localization_fixed_vortex(4), D:\CodexExperiments\classification\20261014_tasks1245\legacy\localization_predicted_class_diagnostic(4), D:\CodexExperiments\classification\20261014_tasks1245\legacy\strong_arc_negative_diagnostic(4), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\localization_fixed_vortex(4), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\strong_arc_negative_diagnostic(4) +4 more; min_group_n=4 |
| `cohort` | categorical | 36 | 0 | 2 levels: new_training(24), legacy_checkpoint(12); min_group_n=12 |
| `class_strategy` | categorical | 36 | 0 | 2 levels: fixed(32), predicted(4); min_group_n=4 |
| `checkpoint_path` | categorical | 36 | 0 | 4 levels: C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(12), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt(8), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(8), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0042\best.pt(8); min_group_n=8 |
| `checkpoint_id` | categorical | 36 | 0 | 4 levels: f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(12), 4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e(8), a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(8), aea747c0c8b9de76f1ae54d8c3ef45b6b09a98f79f5e6e8f2b51fb24e0503b78(8); min_group_n=8 |
| `checkpoint_variant` | categorical | 24 | 12 (33%) | 1 levels: spatial_channel(24); min_group_n=24 |
| `target_class` | boolean | 36 | 0 | 1 levels: 1(36); min_group_n=36 |
| `image_size` | ordinal | 36 | 0 | 1 levels: 440(36); min_group_n=36 |
| `input_signature` | categorical | 36 | 0 | 1 levels: 440(36); min_group_n=36 |
| `condition_config` | categorical | 36 | 0 | 1 levels: clean(36); min_group_n=36 |
| `experiment` | categorical | 36 | 0 | 1 levels: frozen-checkpoint four-map localization(36); min_group_n=36 |
| `source_file` | categorical | 36 | 0 | 9 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\localization_fixed_vortex\summary_metrics.csv(4), D:\CodexExperiments\classification\20261014_tasks1245\legacy\localization_predicted_class_diagnostic\summary_metrics.csv(4), D:\CodexExperiments\classification\20261014_tasks1245\legacy\strong_arc_negative_diagnostic\summary_metrics.csv(4), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\localization_fixed_vortex\summary_metrics.csv(4), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\strong_arc_negative_diagnostic\summary_metrics.csv(4) +4 more; min_group_n=4 |

## Group structure
- Grouped by: `cohort`, `class_strategy`, `map`
- Number of groups: 12
- Group size: min=1, median=2, max=6
- **WARN**: at least one group has n<3 — statistics unreliable; must show all raw points.

## Correlations (Pearson, sorted by |r|)
- `heatmap_threshold` ↔ `iou_threshold` : r = nan (very strong)
- `heatmap_threshold` ↔ `tp` : r = nan (very strong)
- `heatmap_threshold` ↔ `fp` : r = nan (very strong)
- `heatmap_threshold` ↔ `fn` : r = nan (very strong)
- `heatmap_threshold` ↔ `prediction_count` : r = nan (very strong)
- `heatmap_threshold` ↔ `precision` : r = nan (very strong)
- `heatmap_threshold` ↔ `recall` : r = nan (very strong)
- `heatmap_threshold` ↔ `f1` : r = nan (very strong)
- `heatmap_threshold` ↔ `classifier_gated_fp` : r = nan (very strong)
- `heatmap_threshold` ↔ `classifier_gated_fn` : r = nan (very strong)
- ... +143 more pairs

## Warnings
- 列 'map' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'classifier_gated_tp' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'negative_image_with_predictions' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'negative_map_false_positive_rate' 缺失率 56% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'mean_fp_per_negative_image' 缺失率 56% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'negative_classifier_fpr' 缺失率 56% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'negative_gated_map_false_positive_rate' 缺失率 56% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'result_directory' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'class_strategy' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_path' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_id' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_variant' 缺失率 33% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'source_file' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。

## Chart suggestions (preliminary)
- 分类 vs 连续，小样本（每组 n<10）→ **箱线图/小提琴图 + stripplot 叠加原始点**；**避免**只画均值柱状图，会掩盖分布。
- ≥3 个连续变量 → 相关性热力图（['heatmap_threshold', 'iou_threshold', 'tp', 'fp', 'fn']）或 pairplot 散点矩阵
- 分类维度组合数 = 6967296（map, image_count, gt_count, classifier_gated_tp, negative_image_count, negative_image_with_predictions, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, experiment, source_file 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- tp 高度偏态（skew=1.49）→ 考虑对数变换或小提琴图代替均值柱图
- precision 高度偏态（skew=1.50）→ 考虑对数变换或小提琴图代替均值柱图
- recall 高度偏态（skew=1.49）→ 考虑对数变换或小提琴图代替均值柱图
- f1 高度偏态（skew=1.51）→ 考虑对数变换或小提琴图代替均值柱图
- classifier_gated_precision 高度偏态（skew=1.30）→ 考虑对数变换或小提琴图代替均值柱图
- classifier_gated_recall 高度偏态（skew=1.26）→ 考虑对数变换或小提琴图代替均值柱图
- classifier_gated_f1 高度偏态（skew=1.31）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。