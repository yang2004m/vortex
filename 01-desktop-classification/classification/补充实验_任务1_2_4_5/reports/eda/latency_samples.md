# Data profile: <DataFrame>

**Shape:** 1600 rows × 16 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `model` | categorical | 1600 | 0 | 8 levels: legacy(300), trained_spatial_channel_seed_2026(300), trained_spatial_channel_seed_26(300), trained_spatial_channel_seed_42(300), channel_only(100) +3 more; min_group_n=100 |
| `scope` | categorical | 1600 | 0 | 3 levels: classification_forward(800), localization_forward_four_maps(400), localization_with_postprocess(400); min_group_n=400 |
| `repetition` | continuous | 1600 | 0 | mean=50.5, sd=28.9, range=[1, 100], skew=0.00 (approximately symmetric) |
| `time_ms` | continuous | 1600 | 0 | mean=16, sd=6.2, range=[7.31, 44.2], skew=0.56 (moderately skewed); outliers=3 (IQR) |
| `result_directory` | categorical | 1600 | 0 | 8 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\complexity(300), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\complexity(300), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\complexity(300), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\complexity(300), D:\CodexExperiments\classification\20261014_tasks1245\structural_complexity\channel_only(100) +3 more; min_group_n=100 |
| `cohort` | categorical | 1600 | 0 | 2 levels: new_training(1300), legacy_checkpoint(300); min_group_n=300 |
| `class_strategy` | categorical | 1600 | 0 | 1 levels: not_applicable(1600); min_group_n=1600 |
| `checkpoint_path` | categorical | 1600 | 0 | 7 levels: D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(400), C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(300), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt(300), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0042\best.pt(300), D:\CodexExperiments\classification\20261014_tasks1245\training\channel_only\seed_0026\best.pt(100) +2 more; min_group_n=100 |
| `checkpoint_id` | categorical | 1600 | 0 | 7 levels: a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(400), f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(300), 4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e(300), aea747c0c8b9de76f1ae54d8c3ef45b6b09a98f79f5e6e8f2b51fb24e0503b78(300), d556ac37c313771fb3ee6a228892b559e123f84a3cafe591733ecc596ccd7e2f(100) +2 more; min_group_n=100 |
| `checkpoint_variant` | categorical | 1300 | 300 (19%) | 4 levels: spatial_channel(1000), channel_only(100), parallel_spatial_channel(100), spatial_only(100); min_group_n=100 |
| `target_class` | boolean | 0 | 1600 (100%) | 0 levels: ; min_group_n=0 |
| `image_size` | categorical | 1600 | 0 | 1 levels: [1, 1, 440, 440](1600); min_group_n=1600 |
| `input_signature` | categorical | 1600 | 0 | 1 levels: [1, 1, 440, 440](1600); min_group_n=1600 |
| `condition_config` | boolean | 0 | 1600 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | datetime | 1600 | 0 | ? → ? |
| `source_file` | categorical | 1600 | 0 | 8 levels: D:\CodexExperiments\classification\20261014_tasks1245\legacy\complexity\latency_samples.csv(300), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_2026\complexity\latency_samples.csv(300), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_26\complexity\latency_samples.csv(300), D:\CodexExperiments\classification\20261014_tasks1245\new_models\trained_spatial_channel_seed_42\complexity\latency_samples.csv(300), D:\CodexExperiments\classification\20261014_tasks1245\structural_complexity\channel_only\latency_samples.csv(100) +3 more; min_group_n=100 |

## Group structure
- Grouped by: `cohort`, `class_strategy`, `scope`
- Number of groups: 6
- Group size: min=100, median=200, max=700

## Correlations (Pearson, sorted by |r|)
- `repetition` ↔ `time_ms` : r = -0.022 (negligible)

## Warnings
- 列 'target_class' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 时间序列存在：用折线图 (experiment 作 x 轴，repetition/time_ms 作 y 轴) + 误差带
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- 两连续变量 repetition vs time_ms → 散点图（含回归拟合 + r 值）
- 分类维度组合数 = 602112（model, scope, result_directory, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, source_file 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。