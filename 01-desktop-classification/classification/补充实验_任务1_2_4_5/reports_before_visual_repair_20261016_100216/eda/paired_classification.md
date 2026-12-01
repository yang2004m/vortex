# Data profile: <DataFrame>

**Shape:** 72 rows × 24 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `condition` | categorical | 72 | 0 | 18 levels: noise_1(4), noise_2(4), blur_2(4), blur_1(4), contrast_increase_3(4) +13 more; min_group_n=4 |
| `image_count` | ordinal | 72 | 0 | 1 levels: 1095(72); min_group_n=72 |
| `accuracy_difference` | continuous | 72 | 0 | mean=-0.0544, sd=0.0427, range=[-0.197, 0.0146], skew=-0.97 (moderately skewed); outliers=2 (IQR) |
| `accuracy_difference_ci_low` | continuous | 72 | 0 | mean=-0.0785, sd=0.0471, range=[-0.227, -0.00183], skew=-0.81 (moderately skewed); outliers=1 (IQR) |
| `accuracy_difference_ci_high` | continuous | 72 | 0 | mean=-0.0303, sd=0.0384, range=[-0.164, 0.0311], skew=-1.11 (highly skewed); outliers=2 (IQR) |
| `probability_difference` | continuous | 72 | 0 | mean=-0.0396, sd=0.035, range=[-0.173, 0.0026], skew=-1.41 (highly skewed); outliers=2 (IQR) |
| `prediction_change_count` | continuous | 72 | 0 | mean=195, sd=87.3, range=[34, 374], skew=0.15 (approximately symmetric) |
| `clean_wrong_corrupt_right` | continuous | 72 | 0 | mean=67.5, sd=27.9, range=[12, 123], skew=0.16 (approximately symmetric) |
| `clean_right_corrupt_wrong` | continuous | 72 | 0 | mean=127, sd=64.3, range=[22, 295], skew=0.40 (approximately symmetric) |
| `mcnemar_exact_p` | continuous | 72 | 0 | mean=0.0682, sd=0.172, range=[1.98e-30, 1], skew=3.37 (highly skewed); outliers=13 (IQR); -> log axis |
| `ci_unit` | categorical | 72 | 0 | 1 levels: resampled image (paired)(72); min_group_n=72 |
| `inference_limit` | categorical | 72 | 0 | 1 levels: uncorrected exploratory pairwise comparison; reused train/val split(72); min_group_n=72 |
| `result_directory` | categorical | 72 | 0 | 4 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness(18), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\robustness(18), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness(18), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\robustness(18); min_group_n=18 |
| `cohort` | categorical | 72 | 0 | 2 levels: new_training(54), legacy_checkpoint(18); min_group_n=18 |
| `class_strategy` | categorical | 72 | 0 | 1 levels: fixed(72); min_group_n=72 |
| `checkpoint_path` | categorical | 72 | 0 | 4 levels: C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(18), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt(18), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(18), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0042\best.pt(18); min_group_n=18 |
| `checkpoint_id` | categorical | 72 | 0 | 4 levels: f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(18), 4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e(18), a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(18), aea747c0c8b9de76f1ae54d8c3ef45b6b09a98f79f5e6e8f2b51fb24e0503b78(18); min_group_n=18 |
| `checkpoint_variant` | categorical | 54 | 18 (25%) | 1 levels: spatial_channel(54); min_group_n=54 |
| `target_class` | boolean | 72 | 0 | 1 levels: 1(72); min_group_n=72 |
| `image_size` | ordinal | 72 | 0 | 1 levels: 440(72); min_group_n=72 |
| `input_signature` | categorical | 72 | 0 | 1 levels: 440(72); min_group_n=72 |
| `condition_config` | boolean | 0 | 72 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | categorical | 72 | 0 | 1 levels: paired frozen-model robustness(72); min_group_n=72 |
| `source_file` | categorical | 72 | 0 | 4 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness\paired_classification_summary.csv(18), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\robustness\paired_classification_summary.csv(18), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness\paired_classification_summary.csv(18), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\robustness\paired_classification_summary.csv(18); min_group_n=18 |

## Group structure
- Grouped by: `cohort`, `class_strategy`
- Number of groups: 2
- Group size: min=18, median=36, max=54

## Correlations (Pearson, sorted by |r|)
- `accuracy_difference` ↔ `accuracy_difference_ci_low` : r = 0.996 (very strong)
- `accuracy_difference` ↔ `accuracy_difference_ci_high` : r = 0.995 (very strong)
- `accuracy_difference_ci_low` ↔ `accuracy_difference_ci_high` : r = 0.982 (very strong)
- `accuracy_difference_ci_high` ↔ `probability_difference` : r = 0.980 (very strong)
- `prediction_change_count` ↔ `clean_right_corrupt_wrong` : r = 0.978 (very strong)
- `accuracy_difference` ↔ `probability_difference` : r = 0.978 (very strong)
- `accuracy_difference_ci_low` ↔ `probability_difference` : r = 0.967 (very strong)
- `accuracy_difference_ci_low` ↔ `clean_right_corrupt_wrong` : r = -0.951 (very strong)
- `accuracy_difference` ↔ `clean_right_corrupt_wrong` : r = -0.921 (very strong)
- `accuracy_difference_ci_high` ↔ `clean_right_corrupt_wrong` : r = -0.880 (very strong)
- ... +18 more pairs

## Warnings
- 列 'condition' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_variant' 缺失率 25% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['accuracy_difference', 'accuracy_difference_ci_low', 'accuracy_difference_ci_high', 'probability_difference', 'prediction_change_count']）或 pairplot 散点矩阵
- 分类维度组合数 = 9216（condition, image_count, ci_unit, inference_limit, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, experiment, source_file 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- accuracy_difference_ci_high 高度偏态（skew=-1.11）→ 考虑对数变换或小提琴图代替均值柱图
- probability_difference 高度偏态（skew=-1.41）→ 考虑对数变换或小提琴图代替均值柱图
- mcnemar_exact_p 跨数个量级（1.98e-30 ~ 1）→ 用对数 y 轴

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。