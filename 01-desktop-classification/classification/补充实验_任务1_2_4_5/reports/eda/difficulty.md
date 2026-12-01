# Data profile: <DataFrame>

**Shape:** 36 rows × 36 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `split` | categorical | 36 | 0 | 2 levels: localization(32), classification(4); min_group_n=4 |
| `group` | categorical | 36 | 0 | 2 levels: strong_arc_background(20), weak_vortex(16); min_group_n=16 |
| `map` | categorical | 36 | 0 | 5 levels: M0_SAF_only(8), M1_SA_x_SAF(8), M2_PSA_only(8), M3_PSA_x_SAF(8), classification(4); min_group_n=4 |
| `source_type` | categorical | 36 | 0 | 1 levels: AI visual screening, exploratory, not expert annotation(36); min_group_n=36 |
| `reviewers` | categorical | 36 | 0 | 1 levels: ["AI_experiment_audit", "AI_visual_recheck", "AI_visual_recheck_and_experiment_audit"](36); min_group_n=36 |
| `image_count` | ordinal | 36 | 0 | 3 levels: 28(16), 16(16), 40(4); min_group_n=4 |
| `tp` | continuous | 32 | 4 (11%) | mean=2.75, sd=3.33, range=[0, 13], skew=1.37 (highly skewed); outliers=3 (IQR) |
| `fp` | continuous | 32 | 4 (11%) | mean=77.4, sd=37.3, range=[14, 171], skew=0.70 (moderately skewed) |
| `fn` | continuous | 32 | 4 (11%) | mean=23.2, sd=6.94, range=[12, 33], skew=0.18 (approximately symmetric) |
| `gt_count` | ordinal | 32 | 4 (11%) | 2 levels: 33.0(16), 19.0(16); min_group_n=16 |
| `prediction_count` | continuous | 32 | 4 (11%) | mean=80.2, sd=39.2, range=[14, 177], skew=0.66 (moderately skewed) |
| `precision` | continuous | 32 | 4 (11%) | mean=0.029, sd=0.0317, range=[0, 0.11], skew=1.02 (highly skewed); outliers=2 (IQR) |
| `recall` | continuous | 32 | 4 (11%) | mean=0.104, sd=0.118, range=[0, 0.394], skew=0.99 (moderately skewed) |
| `f1` | continuous | 32 | 4 (11%) | mean=0.0449, sd=0.0497, range=[0, 0.172], skew=1.04 (highly skewed); outliers=2 (IQR) |
| `result_directory` | categorical | 36 | 0 | 4 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness(9), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\robustness(9), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness(9), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\robustness(9); min_group_n=9 |
| `cohort` | categorical | 36 | 0 | 2 levels: new_training(27), legacy_checkpoint(9); min_group_n=9 |
| `class_strategy` | categorical | 36 | 0 | 1 levels: fixed(36); min_group_n=36 |
| `checkpoint_path` | categorical | 36 | 0 | 4 levels: C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(9), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt(9), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(9), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0042\best.pt(9); min_group_n=9 |
| `checkpoint_id` | categorical | 36 | 0 | 4 levels: f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(9), 4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e(9), a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(9), aea747c0c8b9de76f1ae54d8c3ef45b6b09a98f79f5e6e8f2b51fb24e0503b78(9); min_group_n=9 |
| `checkpoint_variant` | categorical | 27 | 9 (25%) | 1 levels: spatial_channel(27); min_group_n=27 |
| `target_class` | boolean | 36 | 0 | 1 levels: 1(36); min_group_n=36 |
| `image_size` | ordinal | 36 | 0 | 1 levels: 440(36); min_group_n=36 |
| `input_signature` | categorical | 36 | 0 | 1 levels: 440(36); min_group_n=36 |
| `condition_config` | boolean | 0 | 36 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | categorical | 36 | 0 | 1 levels: paired frozen-model robustness(36); min_group_n=36 |
| `source_file` | categorical | 36 | 0 | 4 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness\reviewed_difficulty_group_metrics.csv(9), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\robustness\reviewed_difficulty_group_metrics.csv(9), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness\reviewed_difficulty_group_metrics.csv(9), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\robustness\reviewed_difficulty_group_metrics.csv(9); min_group_n=9 |
| `correct_count` | ordinal | 4 | 32 (89%) | 3 levels: 35.0(2), 33.0(1), 31.0(1); min_group_n=1 |
| `accuracy` | continuous | 4 | 32 (89%) | mean=0.838, sd=0.0479, range=[0.775, 0.875], skew=-0.32 (approximately symmetric) |
| `macro_precision` | continuous | 4 | 32 (89%) | mean=0.5, sd=0, range=[0.5, 0.5], skew=0.00 (approximately symmetric) |
| `macro_recall` | continuous | 4 | 32 (89%) | mean=0.419, sd=0.0239, range=[0.388, 0.438], skew=-0.32 (approximately symmetric) |
| `macro_f1` | continuous | 4 | 32 (89%) | mean=0.456, sd=0.0143, range=[0.437, 0.467], skew=-0.34 (approximately symmetric) |
| `confusion_matrix` | text | 4 | 32 (89%) |  |
| `negative_image_count` | ordinal | 4 | 32 (89%) | 1 levels: 40.0(4); min_group_n=4 |
| `negative_false_positive_count` | ordinal | 4 | 32 (89%) | 3 levels: 5.0(2), 7.0(1), 9.0(1); min_group_n=1 |
| `negative_classifier_fpr` | continuous | 4 | 32 (89%) | mean=0.163, sd=0.0479, range=[0.125, 0.225], skew=0.32 (approximately symmetric) |
| `mean_true_class_probability` | continuous | 4 | 32 (89%) | mean=0.768, sd=0.092, range=[0.665, 0.86], skew=-0.07 (approximately symmetric) |

## Group structure
- Grouped by: `cohort`, `class_strategy`, `map`
- Number of groups: 10
- Group size: min=1, median=2, max=6
- **WARN**: at least one group has n<3 — statistics unreliable; must show all raw points.

## Warnings
- 列 'split' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'map' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'image_count' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'result_directory' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'cohort' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_path' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_id' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_variant' 缺失率 25% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'source_file' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'correct_count' 缺失率 89% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'correct_count' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'accuracy' 缺失率 89% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'macro_precision' 缺失率 89% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'macro_recall' 缺失率 89% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'macro_f1' 缺失率 89% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'confusion_matrix' 缺失率 89% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'negative_image_count' 缺失率 89% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'negative_image_count' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'negative_false_positive_count' 缺失率 89% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'negative_false_positive_count' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'negative_classifier_fpr' 缺失率 89% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'mean_true_class_probability' 缺失率 89% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 分类 vs 连续，小样本（每组 n<10）→ **箱线图/小提琴图 + stripplot 叠加原始点**；**避免**只画均值柱状图，会掩盖分布。
- ≥3 个连续变量 → 相关性热力图（['tp', 'fp', 'fn', 'prediction_count', 'precision']）或 pairplot 散点矩阵
- 分类维度组合数 = 552960（split, group, map, source_type, reviewers, image_count, gt_count, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, experiment, source_file, correct_count, negative_image_count, negative_false_positive_count 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- tp 高度偏态（skew=1.37）→ 考虑对数变换或小提琴图代替均值柱图
- precision 高度偏态（skew=1.02）→ 考虑对数变换或小提琴图代替均值柱图
- f1 高度偏态（skew=1.04）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。