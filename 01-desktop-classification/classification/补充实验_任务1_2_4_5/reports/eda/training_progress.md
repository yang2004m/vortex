# Data profile: <DataFrame>

**Shape:** 12 rows × 7 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `variant` | categorical | 12 | 0 | 4 levels: channel_only(3), parallel_spatial_channel(3), spatial_channel(3), spatial_only(3); min_group_n=3 |
| `seed` | ordinal | 12 | 0 | 3 levels: 26(4), 42(4), 2026(4); min_group_n=4 |
| `status` | categorical | 12 | 0 | 1 levels: completed(12); min_group_n=12 |
| `completed_epoch` | ordinal | 12 | 0 | 1 levels: 100(12); min_group_n=12 |
| `total_epochs` | ordinal | 12 | 0 | 1 levels: 100(12); min_group_n=12 |
| `error` | boolean | 0 | 12 (100%) | 0 levels: ; min_group_n=0 |
| `result_directory` | text | 12 | 0 |  |

## Group structure
- Grouped by: `variant`
- Number of groups: 4
- Group size: min=3, median=3, max=3
- **WARN**: at least one group has n<10 — use box/violin + stripplot rather than mean-only bar chart.

## Warnings
- 列 'variant' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'seed' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'error' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 数据特征不足以给出特定建议；查 chart_selection.md 的决策框架。

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。