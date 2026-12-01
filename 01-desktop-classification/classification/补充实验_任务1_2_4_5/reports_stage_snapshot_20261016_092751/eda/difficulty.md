# Data profile: <DataFrame>

**Shape:** 18 rows × 36 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `split` | categorical | 18 | 0 | 2 levels: localization(16), classification(2); min_group_n=2 |
| `group` | categorical | 18 | 0 | 2 levels: strong_arc_background(10), weak_vortex(8); min_group_n=8 |
| `map` | categorical | 18 | 0 | 5 levels: M0_SAF_only(4), M1_SA_x_SAF(4), M2_PSA_only(4), M3_PSA_x_SAF(4), classification(2); min_group_n=2 |
| `source_type` | categorical | 18 | 0 | 1 levels: AI visual screening, exploratory, not expert annotation(18); min_group_n=18 |
| `reviewers` | categorical | 18 | 0 | 1 levels: ["AI_experiment_audit", "AI_visual_recheck", "AI_visual_recheck_and_experiment_audit"](18); min_group_n=18 |
| `image_count` | ordinal | 18 | 0 | 3 levels: 28(8), 16(8), 40(2); min_group_n=2 |
| `tp` | continuous | 16 | 2 (11%) | mean=3.69, sd=3.66, range=[0, 13], skew=1.00 (highly skewed); outliers=1 (IQR) |
| `fp` | continuous | 16 | 2 (11%) | mean=83.1, sd=45, range=[14, 171], skew=0.52 (moderately skewed) |
| `fn` | continuous | 16 | 2 (11%) | mean=22.3, sd=7.45, range=[12, 33], skew=0.22 (approximately symmetric) |
| `gt_count` | ordinal | 16 | 2 (11%) | 2 levels: 33.0(8), 19.0(8); min_group_n=8 |
| `prediction_count` | continuous | 16 | 2 (11%) | mean=86.8, sd=46.7, range=[14, 177], skew=0.44 (approximately symmetric) |
| `precision` | continuous | 16 | 2 (11%) | mean=0.0383, sd=0.0365, range=[0, 0.11], skew=0.69 (moderately skewed) |
| `recall` | continuous | 16 | 2 (11%) | mean=0.145, sd=0.132, range=[0, 0.394], skew=0.49 (approximately symmetric) |
| `f1` | continuous | 16 | 2 (11%) | mean=0.0603, sd=0.0569, range=[0, 0.172], skew=0.67 (moderately skewed) |
| `result_directory` | categorical | 18 | 0 | 2 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness(9), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness(9); min_group_n=9 |
| `cohort` | categorical | 18 | 0 | 2 levels: legacy_checkpoint(9), new_training(9); min_group_n=9 |
| `class_strategy` | categorical | 18 | 0 | 1 levels: fixed(18); min_group_n=18 |
| `checkpoint_path` | categorical | 18 | 0 | 2 levels: C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(9), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(9); min_group_n=9 |
| `checkpoint_id` | categorical | 18 | 0 | 2 levels: f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(9), a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(9); min_group_n=9 |
| `checkpoint_variant` | categorical | 9 | 9 (50%) | 1 levels: spatial_channel(9); min_group_n=9 |
| `target_class` | boolean | 18 | 0 | 1 levels: 1(18); min_group_n=18 |
| `image_size` | ordinal | 18 | 0 | 1 levels: 440(18); min_group_n=18 |
| `input_signature` | categorical | 18 | 0 | 1 levels: 440(18); min_group_n=18 |
| `condition_config` | boolean | 0 | 18 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | categorical | 18 | 0 | 1 levels: paired frozen-model robustness(18); min_group_n=18 |
| `source_file` | categorical | 18 | 0 | 2 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness\reviewed_difficulty_group_metrics.csv(9), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness\reviewed_difficulty_group_metrics.csv(9); min_group_n=9 |
| `correct_count` | ordinal | 2 | 16 (89%) | 2 levels: 35.0(1), 33.0(1); min_group_n=1 |
| `accuracy` | continuous | 2 | 16 (89%) | mean=0.85, sd=0.0354, range=[0.825, 0.875], skew=nan (unknown) |
| `macro_precision` | continuous | 2 | 16 (89%) | mean=0.5, sd=0, range=[0.5, 0.5], skew=nan (unknown) |
| `macro_recall` | continuous | 2 | 16 (89%) | mean=0.425, sd=0.0177, range=[0.412, 0.438], skew=nan (unknown) |
| `macro_f1` | continuous | 2 | 16 (89%) | mean=0.459, sd=0.0103, range=[0.452, 0.467], skew=nan (unknown) |
| `confusion_matrix` | text | 2 | 16 (89%) |  |
| `negative_image_count` | ordinal | 2 | 16 (89%) | 1 levels: 40.0(2); min_group_n=2 |
| `negative_false_positive_count` | ordinal | 2 | 16 (89%) | 2 levels: 5.0(1), 7.0(1); min_group_n=1 |
| `negative_classifier_fpr` | continuous | 2 | 16 (89%) | mean=0.15, sd=0.0354, range=[0.125, 0.175], skew=nan (unknown) |
| `mean_true_class_probability` | continuous | 2 | 16 (89%) | mean=0.775, sd=0.079, range=[0.719, 0.83], skew=nan (unknown) |

## Group structure
- Grouped by: `cohort`, `class_strategy`, `map`
- Number of groups: 10
- Group size: min=1, median=2, max=2
- **WARN**: at least one group has n<3 — statistics unreliable; must show all raw points.

## Warnings
- 列 'split' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'group' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'map' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'image_count' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'gt_count' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'result_directory' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'cohort' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_path' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_id' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_variant' 缺失率 50% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'checkpoint_variant' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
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
- 分类维度组合数 = 15360（split, group, map, source_type, reviewers, image_count, gt_count, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, experiment, source_file, correct_count, negative_image_count, negative_false_positive_count 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- tp 高度偏态（skew=1.00）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。