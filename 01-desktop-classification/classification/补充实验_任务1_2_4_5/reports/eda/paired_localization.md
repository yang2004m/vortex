# Data profile: <DataFrame>

**Shape:** 288 rows × 26 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `condition` | categorical | 288 | 0 | 18 levels: noise_1(16), noise_2(16), blur_2(16), blur_1(16), contrast_increase_3(16) +13 more; min_group_n=16 |
| `map` | categorical | 288 | 0 | 4 levels: M0_SAF_only(72), M1_SA_x_SAF(72), M2_PSA_only(72), M3_PSA_x_SAF(72); min_group_n=72 |
| `image_count` | ordinal | 288 | 0 | 1 levels: 39(288); min_group_n=288 |
| `clean_precision` | continuous | 288 | 0 | mean=0.0289, sd=0.0286, range=[0, 0.0955], skew=0.99 (moderately skewed); outliers=36 (IQR) |
| `clean_recall` | continuous | 288 | 0 | mean=0.1, sd=0.102, range=[0, 0.333], skew=1.00 (highly skewed); outliers=18 (IQR) |
| `clean_f1` | continuous | 288 | 0 | mean=0.0446, sd=0.0446, range=[0, 0.149], skew=1.01 (highly skewed); outliers=36 (IQR) |
| `corrupt_precision` | continuous | 288 | 0 | mean=0.0268, sd=0.0243, range=[0, 0.101], skew=0.68 (moderately skewed) |
| `corrupt_recall` | continuous | 288 | 0 | mean=0.088, sd=0.0831, range=[0, 0.311], skew=0.74 (moderately skewed) |
| `corrupt_f1` | continuous | 288 | 0 | mean=0.0405, sd=0.0369, range=[0, 0.152], skew=0.69 (moderately skewed) |
| `pooled_f1_difference` | continuous | 288 | 0 | mean=-0.0041, sd=0.0256, range=[-0.103, 0.0647], skew=-0.70 (moderately skewed); outliers=39 (IQR) |
| `f1_difference_ci_low` | continuous | 288 | 0 | mean=-0.0384, sd=0.0412, range=[-0.176, 0.0174], skew=-0.86 (moderately skewed); outliers=1 (IQR) |
| `f1_difference_ci_high` | continuous | 288 | 0 | mean=0.031, sd=0.0329, range=[-0.0335, 0.13], skew=0.66 (moderately skewed) |
| `ci_unit` | categorical | 288 | 0 | 1 levels: paired resampled images; each retains all its boxes(288); min_group_n=288 |
| `inference_limit` | categorical | 288 | 0 | 1 levels: 39-image exploratory subset; no event grouping correction(288); min_group_n=288 |
| `result_directory` | categorical | 288 | 0 | 4 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness(72), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\robustness(72), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness(72), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\robustness(72); min_group_n=72 |
| `cohort` | categorical | 288 | 0 | 2 levels: new_training(216), legacy_checkpoint(72); min_group_n=72 |
| `class_strategy` | categorical | 288 | 0 | 1 levels: fixed(288); min_group_n=288 |
| `checkpoint_path` | categorical | 288 | 0 | 4 levels: C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(72), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt(72), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(72), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0042\best.pt(72); min_group_n=72 |
| `checkpoint_id` | categorical | 288 | 0 | 4 levels: f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(72), 4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e(72), a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(72), aea747c0c8b9de76f1ae54d8c3ef45b6b09a98f79f5e6e8f2b51fb24e0503b78(72); min_group_n=72 |
| `checkpoint_variant` | categorical | 216 | 72 (25%) | 1 levels: spatial_channel(216); min_group_n=216 |
| `target_class` | boolean | 288 | 0 | 1 levels: 1(288); min_group_n=288 |
| `image_size` | ordinal | 288 | 0 | 1 levels: 440(288); min_group_n=288 |
| `input_signature` | categorical | 288 | 0 | 1 levels: 440(288); min_group_n=288 |
| `condition_config` | boolean | 0 | 288 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | categorical | 288 | 0 | 1 levels: paired frozen-model robustness(288); min_group_n=288 |
| `source_file` | categorical | 288 | 0 | 4 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness\paired_localization_summary.csv(72), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\robustness\paired_localization_summary.csv(72), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness\paired_localization_summary.csv(72), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\robustness\paired_localization_summary.csv(72); min_group_n=72 |

## Group structure
- Grouped by: `cohort`, `class_strategy`, `map`
- Number of groups: 8
- Group size: min=18, median=36, max=54

## Correlations (Pearson, sorted by |r|)
- `clean_precision` ↔ `clean_f1` : r = 0.999 (very strong)
- `corrupt_precision` ↔ `corrupt_f1` : r = 0.994 (very strong)
- `clean_recall` ↔ `clean_f1` : r = 0.990 (very strong)
- `clean_precision` ↔ `clean_recall` : r = 0.984 (very strong)
- `corrupt_recall` ↔ `corrupt_f1` : r = 0.968 (very strong)
- `corrupt_precision` ↔ `corrupt_recall` : r = 0.938 (very strong)
- `clean_recall` ↔ `corrupt_recall` : r = 0.852 (very strong)
- `clean_precision` ↔ `f1_difference_ci_low` : r = -0.844 (very strong)
- `clean_f1` ↔ `corrupt_recall` : r = 0.843 (very strong)
- `clean_f1` ↔ `f1_difference_ci_low` : r = -0.840 (very strong)
- ... +26 more pairs

## Warnings
- 列 'checkpoint_variant' 缺失率 25% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['clean_precision', 'clean_recall', 'clean_f1', 'corrupt_precision', 'corrupt_recall']）或 pairplot 散点矩阵
- 分类维度组合数 = 36864（condition, map, image_count, ci_unit, inference_limit, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, experiment, source_file 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- clean_recall 高度偏态（skew=1.00）→ 考虑对数变换或小提琴图代替均值柱图
- clean_f1 高度偏态（skew=1.01）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。