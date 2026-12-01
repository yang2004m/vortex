# Data profile: <DataFrame>

**Shape:** 1440 rows × 25 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `map` | categorical | 1440 | 0 | 4 levels: M0_SAF_only(360), M1_SA_x_SAF(360), M2_PSA_only(360), M3_PSA_x_SAF(360); min_group_n=360 |
| `heatmap_threshold` | continuous | 1440 | 0 | mean=0.275, sd=0.144, range=[0.05, 0.5], skew=-0.00 (approximately symmetric) |
| `iou_threshold` | continuous | 1440 | 0 | mean=0.5, sd=0.258, range=[0.1, 0.9], skew=0.00 (approximately symmetric) |
| `analysis_type` | categorical | 1440 | 0 | 1 levels: diagnostic(1440); min_group_n=1440 |
| `image_count` | ordinal | 1440 | 0 | 1 levels: 39(1440); min_group_n=1440 |
| `tp` | continuous | 1440 | 0 | mean=5.11, sd=8.45, range=[0, 42], skew=2.16 (highly skewed); outliers=133 (IQR) |
| `fp` | continuous | 1440 | 0 | mean=122, sd=59, range=[36, 331], skew=1.18 (highly skewed); outliers=50 (IQR) |
| `fn` | continuous | 1440 | 0 | mean=39.9, sd=8.45, range=[3, 45], skew=-2.16 (highly skewed); outliers=133 (IQR) |
| `gt_count` | ordinal | 1440 | 0 | 1 levels: 45(1440); min_group_n=1440 |
| `prediction_count` | continuous | 1440 | 0 | mean=127, sd=60.7, range=[37, 331], skew=1.11 (highly skewed); outliers=54 (IQR) |
| `precision` | continuous | 1440 | 0 | mean=0.0382, sd=0.0621, range=[0, 0.344], skew=2.20 (highly skewed); outliers=133 (IQR) |
| `recall` | continuous | 1440 | 0 | mean=0.113, sd=0.188, range=[0, 0.933], skew=2.16 (highly skewed); outliers=133 (IQR) |
| `f1` | continuous | 1440 | 0 | mean=0.0556, sd=0.0903, range=[0, 0.464], skew=2.14 (highly skewed); outliers=127 (IQR) |
| `result_directory` | categorical | 1440 | 0 | 4 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\sensitivity(360), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\sensitivity(360), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\sensitivity(360), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\sensitivity(360); min_group_n=360 |
| `cohort` | categorical | 1440 | 0 | 2 levels: new_training(1080), legacy_checkpoint(360); min_group_n=360 |
| `class_strategy` | categorical | 1440 | 0 | 1 levels: fixed(1440); min_group_n=1440 |
| `checkpoint_path` | categorical | 1440 | 0 | 4 levels: C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(360), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt(360), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(360), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0042\best.pt(360); min_group_n=360 |
| `checkpoint_id` | categorical | 1440 | 0 | 4 levels: f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(360), 4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e(360), a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(360), aea747c0c8b9de76f1ae54d8c3ef45b6b09a98f79f5e6e8f2b51fb24e0503b78(360); min_group_n=360 |
| `checkpoint_variant` | categorical | 1080 | 360 (25%) | 1 levels: spatial_channel(1080); min_group_n=1080 |
| `target_class` | boolean | 1440 | 0 | 1 levels: 1(1440); min_group_n=1440 |
| `image_size` | ordinal | 1440 | 0 | 1 levels: 440(1440); min_group_n=1440 |
| `input_signature` | categorical | 1440 | 0 | 1 levels: 440(1440); min_group_n=1440 |
| `condition_config` | categorical | 1440 | 0 | 1 levels: clean(1440); min_group_n=1440 |
| `experiment` | categorical | 1440 | 0 | 1 levels: diagnostic threshold and IoU grid, no model retraining(1440); min_group_n=1440 |
| `source_file` | categorical | 1440 | 0 | 4 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\sensitivity\threshold_grid.csv(360), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\sensitivity\threshold_grid.csv(360), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\sensitivity\threshold_grid.csv(360), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\sensitivity\threshold_grid.csv(360); min_group_n=360 |

## Group structure
- Grouped by: `cohort`, `class_strategy`, `map`
- Number of groups: 8
- Group size: min=90, median=180, max=270

## Correlations (Pearson, sorted by |r|)
- `tp` ↔ `fn` : r = -1.000 (very strong)
- `tp` ↔ `recall` : r = 1.000 (very strong)
- `fn` ↔ `recall` : r = -1.000 (very strong)
- `precision` ↔ `f1` : r = 0.995 (very strong)
- `fp` ↔ `prediction_count` : r = 0.990 (very strong)
- `recall` ↔ `f1` : r = 0.955 (very strong)
- `tp` ↔ `f1` : r = 0.955 (very strong)
- `fn` ↔ `f1` : r = -0.955 (very strong)
- `fn` ↔ `precision` : r = -0.923 (very strong)
- `precision` ↔ `recall` : r = 0.923 (very strong)
- ... +26 more pairs

## Warnings
- 列 'checkpoint_variant' 缺失率 25% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['heatmap_threshold', 'iou_threshold', 'tp', 'fp', 'fn']）或 pairplot 散点矩阵
- 分类维度组合数 = 2048（map, analysis_type, image_count, gt_count, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, experiment, source_file 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- tp 高度偏态（skew=2.16）→ 考虑对数变换或小提琴图代替均值柱图
- fp 高度偏态（skew=1.18）→ 考虑对数变换或小提琴图代替均值柱图
- fn 高度偏态（skew=-2.16）→ 考虑对数变换或小提琴图代替均值柱图
- prediction_count 高度偏态（skew=1.11）→ 考虑对数变换或小提琴图代替均值柱图
- precision 高度偏态（skew=2.20）→ 考虑对数变换或小提琴图代替均值柱图
- recall 高度偏态（skew=2.16）→ 考虑对数变换或小提琴图代替均值柱图
- f1 高度偏态（skew=2.14）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。