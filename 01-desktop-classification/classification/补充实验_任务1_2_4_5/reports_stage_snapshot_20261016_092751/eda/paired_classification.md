# Data profile: <DataFrame>

**Shape:** 36 rows × 24 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `condition` | text | 36 | 0 |  |
| `image_count` | ordinal | 36 | 0 | 1 levels: 1095(36); min_group_n=36 |
| `accuracy_difference` | continuous | 36 | 0 | mean=-0.0548, sd=0.0369, range=[-0.144, 0.0146], skew=-0.34 (approximately symmetric) |
| `accuracy_difference_ci_low` | continuous | 36 | 0 | mean=-0.0791, sd=0.042, range=[-0.175, -0.00183], skew=-0.25 (approximately symmetric) |
| `accuracy_difference_ci_high` | continuous | 36 | 0 | mean=-0.0307, sd=0.0321, range=[-0.113, 0.0311], skew=-0.44 (approximately symmetric) |
| `probability_difference` | continuous | 36 | 0 | mean=-0.0376, sd=0.0279, range=[-0.116, 0.00174], skew=-0.76 (moderately skewed) |
| `prediction_change_count` | continuous | 36 | 0 | mean=196, sd=86.8, range=[42, 356], skew=0.13 (approximately symmetric) |
| `clean_wrong_corrupt_right` | continuous | 36 | 0 | mean=67.8, sd=27.3, range=[12, 123], skew=0.15 (approximately symmetric) |
| `clean_right_corrupt_wrong` | continuous | 36 | 0 | mean=128, sd=61.9, range=[29, 246], skew=0.17 (approximately symmetric) |
| `mcnemar_exact_p` | continuous | 36 | 0 | mean=0.0484, sd=0.12, range=[1.94e-18, 0.558], skew=2.94 (highly skewed); outliers=7 (IQR); -> log axis |
| `ci_unit` | categorical | 36 | 0 | 1 levels: resampled image (paired)(36); min_group_n=36 |
| `inference_limit` | categorical | 36 | 0 | 1 levels: uncorrected exploratory pairwise comparison; reused train/val split(36); min_group_n=36 |
| `result_directory` | categorical | 36 | 0 | 2 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness(18), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness(18); min_group_n=18 |
| `cohort` | categorical | 36 | 0 | 2 levels: legacy_checkpoint(18), new_training(18); min_group_n=18 |
| `class_strategy` | categorical | 36 | 0 | 1 levels: fixed(36); min_group_n=36 |
| `checkpoint_path` | categorical | 36 | 0 | 2 levels: C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(18), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(18); min_group_n=18 |
| `checkpoint_id` | categorical | 36 | 0 | 2 levels: f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(18), a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(18); min_group_n=18 |
| `checkpoint_variant` | categorical | 18 | 18 (50%) | 1 levels: spatial_channel(18); min_group_n=18 |
| `target_class` | boolean | 36 | 0 | 1 levels: 1(36); min_group_n=36 |
| `image_size` | ordinal | 36 | 0 | 1 levels: 440(36); min_group_n=36 |
| `input_signature` | categorical | 36 | 0 | 1 levels: 440(36); min_group_n=36 |
| `condition_config` | boolean | 0 | 36 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | categorical | 36 | 0 | 1 levels: paired frozen-model robustness(36); min_group_n=36 |
| `source_file` | categorical | 36 | 0 | 2 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\robustness\paired_classification_summary.csv(18), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\robustness\paired_classification_summary.csv(18); min_group_n=18 |

## Group structure
- Grouped by: `cohort`, `class_strategy`
- Number of groups: 2
- Group size: min=18, median=18, max=18

## Correlations (Pearson, sorted by |r|)
- `accuracy_difference` ↔ `accuracy_difference_ci_low` : r = 0.997 (very strong)
- `accuracy_difference` ↔ `accuracy_difference_ci_high` : r = 0.995 (very strong)
- `prediction_change_count` ↔ `clean_right_corrupt_wrong` : r = 0.988 (very strong)
- `accuracy_difference_ci_low` ↔ `accuracy_difference_ci_high` : r = 0.985 (very strong)
- `accuracy_difference_ci_high` ↔ `probability_difference` : r = 0.973 (very strong)
- `accuracy_difference` ↔ `probability_difference` : r = 0.968 (very strong)
- `accuracy_difference_ci_low` ↔ `clean_right_corrupt_wrong` : r = -0.966 (very strong)
- `accuracy_difference_ci_low` ↔ `probability_difference` : r = 0.956 (very strong)
- `accuracy_difference` ↔ `clean_right_corrupt_wrong` : r = -0.944 (very strong)
- `prediction_change_count` ↔ `clean_wrong_corrupt_right` : r = 0.937 (very strong)
- ... +18 more pairs

## Warnings
- 列 'checkpoint_variant' 缺失率 50% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['accuracy_difference', 'accuracy_difference_ci_low', 'accuracy_difference_ci_high', 'probability_difference', 'prediction_change_count']）或 pairplot 散点矩阵
- 分类维度组合数 = 32（image_count, ci_unit, inference_limit, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, experiment, source_file 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- mcnemar_exact_p 跨数个量级（1.94e-18 ~ 0.558）→ 用对数 y 轴

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。