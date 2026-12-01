# Data profile: <DataFrame>

**Shape:** 144 rows × 26 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `condition` | categorical | 144 | 0 | 18 levels: noise_1(8), noise_2(8), blur_2(8), blur_1(8), contrast_increase_3(8) +13 more; min_group_n=8 |
| `map` | categorical | 144 | 0 | 4 levels: M0_SAF_only(36), M1_SA_x_SAF(36), M2_PSA_only(36), M3_PSA_x_SAF(36); min_group_n=36 |
| `image_count` | ordinal | 144 | 0 | 1 levels: 39(144); min_group_n=144 |
| `clean_precision` | continuous | 144 | 0 | mean=0.0339, sd=0.0327, range=[0, 0.0955], skew=0.84 (moderately skewed); outliers=18 (IQR) |
| `clean_recall` | continuous | 144 | 0 | mean=0.122, sd=0.113, range=[0, 0.333], skew=0.75 (moderately skewed) |
| `clean_f1` | continuous | 144 | 0 | mean=0.0528, sd=0.0507, range=[0, 0.149], skew=0.84 (moderately skewed); outliers=18 (IQR) |
| `corrupt_precision` | continuous | 144 | 0 | mean=0.0301, sd=0.0267, range=[0, 0.101], skew=0.57 (moderately skewed) |
| `corrupt_recall` | continuous | 144 | 0 | mean=0.102, sd=0.0897, range=[0, 0.311], skew=0.50 (moderately skewed) |
| `corrupt_f1` | continuous | 144 | 0 | mean=0.0457, sd=0.0403, range=[0, 0.152], skew=0.56 (moderately skewed) |
| `pooled_f1_difference` | continuous | 144 | 0 | mean=-0.00708, sd=0.0272, range=[-0.103, 0.0622], skew=-0.80 (moderately skewed); outliers=10 (IQR) |
| `f1_difference_ci_low` | continuous | 144 | 0 | mean=-0.043, sd=0.0447, range=[-0.176, 0.0174], skew=-0.80 (moderately skewed); outliers=1 (IQR) |
| `f1_difference_ci_high` | continuous | 144 | 0 | mean=0.0285, sd=0.0328, range=[-0.0335, 0.117], skew=0.72 (moderately skewed) |
| `ci_unit` | categorical | 144 | 0 | 1 levels: paired resampled images; each retains all its boxes(144); min_group_n=144 |
| `inference_limit` | categorical | 144 | 0 | 1 levels: 39-image exploratory subset; no event grouping correction(144); min_group_n=144 |
| `result_directory` | categorical | 144 | 0 | 2 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness(72), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness(72); min_group_n=72 |
| `cohort` | categorical | 144 | 0 | 2 levels: legacy_checkpoint(72), new_training(72); min_group_n=72 |
| `class_strategy` | categorical | 144 | 0 | 1 levels: fixed(144); min_group_n=144 |
| `checkpoint_path` | categorical | 144 | 0 | 2 levels: C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(72), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(72); min_group_n=72 |
| `checkpoint_id` | categorical | 144 | 0 | 2 levels: f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(72), a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(72); min_group_n=72 |
| `checkpoint_variant` | categorical | 72 | 72 (50%) | 1 levels: spatial_channel(72); min_group_n=72 |
| `target_class` | boolean | 144 | 0 | 1 levels: 1(144); min_group_n=144 |
| `image_size` | ordinal | 144 | 0 | 1 levels: 440(144); min_group_n=144 |
| `input_signature` | categorical | 144 | 0 | 1 levels: 440(144); min_group_n=144 |
| `condition_config` | boolean | 0 | 144 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | categorical | 144 | 0 | 1 levels: paired frozen-model robustness(144); min_group_n=144 |
| `source_file` | categorical | 144 | 0 | 2 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness\paired_localization_summary.csv(72), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness\paired_localization_summary.csv(72); min_group_n=72 |

## Group structure
- Grouped by: `cohort`, `class_strategy`, `map`
- Number of groups: 8
- Group size: min=18, median=18, max=18

## Correlations (Pearson, sorted by |r|)
- `clean_precision` ↔ `clean_f1` : r = 0.999 (very strong)
- `corrupt_precision` ↔ `corrupt_f1` : r = 0.994 (very strong)
- `clean_recall` ↔ `clean_f1` : r = 0.990 (very strong)
- `clean_precision` ↔ `clean_recall` : r = 0.985 (very strong)
- `corrupt_recall` ↔ `corrupt_f1` : r = 0.964 (very strong)
- `corrupt_precision` ↔ `corrupt_recall` : r = 0.932 (very strong)
- `clean_recall` ↔ `corrupt_recall` : r = 0.877 (very strong)
- `clean_f1` ↔ `corrupt_recall` : r = 0.861 (very strong)
- `clean_precision` ↔ `f1_difference_ci_low` : r = -0.859 (very strong)
- `clean_f1` ↔ `f1_difference_ci_low` : r = -0.857 (very strong)
- ... +26 more pairs

## Warnings
- 列 'condition' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_variant' 缺失率 50% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['clean_precision', 'clean_recall', 'clean_f1', 'corrupt_precision', 'corrupt_recall']）或 pairplot 散点矩阵
- 分类维度组合数 = 2304（condition, map, image_count, ci_unit, inference_limit, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, experiment, source_file 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。