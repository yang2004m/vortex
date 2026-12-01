# Data profile: <DataFrame>

**Shape:** 4 rows × 23 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `map` | text | 4 | 0 |  |
| `variant` | categorical | 4 | 0 | 1 levels: spatial_channel(4); min_group_n=4 |
| `cohort` | categorical | 4 | 0 | 1 levels: new_training(4); min_group_n=4 |
| `class_strategy` | categorical | 4 | 0 | 1 levels: fixed(4); min_group_n=4 |
| `target_class` | boolean | 4 | 0 | 1 levels: 1(4); min_group_n=4 |
| `condition` | categorical | 4 | 0 | 1 levels: clean(4); min_group_n=4 |
| `n_seeds` | ordinal | 4 | 0 | 1 levels: 3(4); min_group_n=4 |
| `seeds` | categorical | 4 | 0 | 1 levels: 26;42;2026(4); min_group_n=4 |
| `image_count_per_seed` | ordinal | 4 | 0 | 1 levels: 39(4); min_group_n=4 |
| `gt_count_per_seed` | ordinal | 4 | 0 | 1 levels: 45(4); min_group_n=4 |
| `heatmap_threshold` | continuous | 4 | 0 | mean=0.2, sd=0, range=[0.2, 0.2], skew=0.00 (approximately symmetric) |
| `iou_threshold` | continuous | 4 | 0 | mean=0.5, sd=0, range=[0.5, 0.5], skew=0.00 (approximately symmetric) |
| `iou_comparison` | categorical | 4 | 0 | 1 levels: >(4); min_group_n=4 |
| `classifier_gate` | categorical | 4 | 0 | 1 levels: ungated primary map metrics(4); min_group_n=4 |
| `image_manifest_sha256` | categorical | 4 | 0 | 1 levels: 452fa5ae13df91f1b925d4b9d8b8b162dc373bbbb496eab9577637fbd351b683(4); min_group_n=4 |
| `source_files` | categorical | 4 | 0 | 1 levels: ["D:\\CodexExperiments\\classification\\20261014_tasks1245\\new_models\\trained_spatial_channel_seed_26\\localization_fixed_vortex\\summary_metrics.csv", "D:\\CodexExperiments\\classification\\20261014_tasks1245\\new_models\\trained_spatial_channel_seed_42\\localization_fixed_vortex\\summary_metrics.csv", "D:\\CodexExperiments\\classification\\20261014_tasks1245\\new_models\\trained_spatial_channel_seed_2026\\localization_fixed_vortex\\summary_metrics.csv"](4); min_group_n=4 |
| `checkpoint_ids` | categorical | 4 | 0 | 1 levels: ["a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d", "aea747c0c8b9de76f1ae54d8c3ef45b6b09a98f79f5e6e8f2b51fb24e0503b78", "4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e"](4); min_group_n=4 |
| `precision_mean` | continuous | 4 | 0 | mean=0.027, sd=0.026, range=[0, 0.0624], skew=0.35 (approximately symmetric); outliers=1 (IQR) |
| `precision_std` | continuous | 4 | 0 | mean=0.0117, sd=0.00859, range=[0, 0.0206], skew=-0.34 (approximately symmetric) |
| `recall_mean` | continuous | 4 | 0 | mean=0.087, sd=0.0949, range=[0, 0.222], skew=0.52 (moderately skewed); outliers=1 (IQR) |
| `recall_std` | continuous | 4 | 0 | mean=0.0374, sd=0.0315, range=[0, 0.077], skew=0.08 (approximately symmetric) |
| `f1_mean` | continuous | 4 | 0 | mean=0.041, sd=0.0407, range=[0, 0.0973], skew=0.40 (approximately symmetric); outliers=1 (IQR) |
| `f1_std` | continuous | 4 | 0 | mean=0.0177, sd=0.0134, range=[0, 0.0324], skew=-0.24 (approximately symmetric) |

## Group structure
- Grouped by: `variant`, `cohort`, `class_strategy`
- Number of groups: 1
- Group size: min=4, median=4, max=4
- **WARN**: at least one group has n<10 — use box/violin + stripplot rather than mean-only bar chart.

## Warnings
- 列 'variant' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'cohort' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'class_strategy' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'target_class' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'condition' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'n_seeds' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'seeds' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'image_count_per_seed' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'gt_count_per_seed' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'iou_comparison' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'classifier_gate' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'image_manifest_sha256' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'source_files' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_ids' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。

## Chart suggestions (preliminary)
- 分类 vs 连续，小样本（每组 n<10）→ **箱线图/小提琴图 + stripplot 叠加原始点**；**避免**只画均值柱状图，会掩盖分布。
- ≥3 个连续变量 → 相关性热力图（['heatmap_threshold', 'iou_threshold', 'precision_mean', 'precision_std', 'recall_mean']）或 pairplot 散点矩阵

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。