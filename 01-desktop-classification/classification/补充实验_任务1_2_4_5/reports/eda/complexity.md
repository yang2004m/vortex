# Data profile: <DataFrame>

**Shape:** 16 rows × 34 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `model` | text | 16 | 0 |  |
| `scope` | categorical | 16 | 0 | 3 levels: classification_forward(8), localization_forward_four_maps(4), localization_with_postprocess(4); min_group_n=4 |
| `parameters` | ordinal | 16 | 0 | 2 levels: 34096642(14), 25683458(2); min_group_n=2 |
| `counted_flops` | ordinal | 16 | 0 | 4 levels: 31912792864(8), 30175032096(6), 20806234912(1), 23038161696(1); min_group_n=1 |
| `counted_macs` | ordinal | 16 | 0 | 4 levels: 15945625600(8), 15076745216(6), 10395631616(1), 11511586816(1); min_group_n=1 |
| `gflops` | continuous | 16 | 0 | mean=30, sd=3.29, range=[20.8, 31.9], skew=-1.87 (highly skewed); outliers=2 (IQR) |
| `attention_matmul_covered` | categorical | 16 | 0 | 1 levels: True(16); min_group_n=16 |
| `device` | categorical | 16 | 0 | 1 levels: cuda:0(16); min_group_n=16 |
| `hardware` | categorical | 16 | 0 | 1 levels: NVIDIA GeForce RTX 2060(16); min_group_n=16 |
| `dtype` | categorical | 16 | 0 | 1 levels: torch.float32(16); min_group_n=16 |
| `batch_size` | boolean | 16 | 0 | 1 levels: 1(16); min_group_n=16 |
| `warmup_count` | ordinal | 16 | 0 | 1 levels: 20(16); min_group_n=16 |
| `repetition_count` | ordinal | 16 | 0 | 1 levels: 100(16); min_group_n=16 |
| `mean_ms` | continuous | 16 | 0 | mean=16, sd=6.19, range=[8.02, 25.2], skew=0.32 (approximately symmetric) |
| `std_ms` | continuous | 16 | 0 | mean=1.35, sd=0.836, range=[0.418, 3.05], skew=0.56 (moderately skewed) |
| `median_ms` | continuous | 16 | 0 | mean=15.8, sd=6.19, range=[7.48, 25], skew=0.31 (approximately symmetric) |
| `p90_ms` | continuous | 16 | 0 | mean=17, sd=6.63, range=[8.93, 27.3], skew=0.40 (approximately symmetric) |
| `min_ms` | continuous | 16 | 0 | mean=14.4, sd=5.21, range=[7.31, 21.7], skew=0.23 (approximately symmetric) |
| `max_ms` | continuous | 16 | 0 | mean=24.3, sd=11.4, range=[9.97, 44.2], skew=0.43 (approximately symmetric) |
| `median_absolute_deviation_ms` | continuous | 16 | 0 | mean=0.504, sd=0.393, range=[0.0793, 1.3], skew=1.02 (highly skewed); outliers=2 (IQR) |
| `peak_allocated_gpu_bytes` | ordinal | 16 | 0 | 7 levels: 240256000(6), 226058752(3), 206701568(2), 218669056(2), 192504320(1) +2 more; min_group_n=1 |
| `synchronization` | categorical | 16 | 0 | 1 levels: torch.cuda.synchronize before+after each measurement(16); min_group_n=16 |
| `result_directory` | text | 16 | 0 |  |
| `cohort` | categorical | 16 | 0 | 2 levels: new_training(13), legacy_checkpoint(3); min_group_n=3 |
| `class_strategy` | categorical | 16 | 0 | 1 levels: not_applicable(16); min_group_n=16 |
| `checkpoint_path` | categorical | 16 | 0 | 7 levels: D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0026\best.pt(4), C:\Users\DeepLearningGroup\Desktop\classification\classification\VIT\result\p2_440_22\model_best.pth(3), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt(3), D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_0042\best.pt(3), D:\CodexExperiments\classification\20261014_tasks1245\training\channel_only\seed_0026\best.pt(1) +2 more; min_group_n=1 |
| `checkpoint_id` | categorical | 16 | 0 | 7 levels: a5c5e6ccc8b24e7d090e7f42eb31dd653cbc5190f63075bb886cb0540a99352d(4), f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5(3), 4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e(3), aea747c0c8b9de76f1ae54d8c3ef45b6b09a98f79f5e6e8f2b51fb24e0503b78(3), d556ac37c313771fb3ee6a228892b559e123f84a3cafe591733ecc596ccd7e2f(1) +2 more; min_group_n=1 |
| `checkpoint_variant` | categorical | 13 | 3 (19%) | 4 levels: spatial_channel(10), channel_only(1), parallel_spatial_channel(1), spatial_only(1); min_group_n=1 |
| `target_class` | boolean | 0 | 16 (100%) | 0 levels: ; min_group_n=0 |
| `image_size` | categorical | 16 | 0 | 1 levels: [1, 1, 440, 440](16); min_group_n=16 |
| `input_signature` | categorical | 16 | 0 | 1 levels: [1, 1, 440, 440](16); min_group_n=16 |
| `condition_config` | boolean | 0 | 16 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | datetime | 16 | 0 | ? → ? |
| `source_file` | text | 16 | 0 |  |

## Group structure
- Grouped by: `cohort`, `class_strategy`, `scope`
- Number of groups: 6
- Group size: min=1, median=2, max=7
- **WARN**: at least one group has n<3 — statistics unreliable; must show all raw points.

## Correlations (Pearson, sorted by |r|)
- `mean_ms` ↔ `median_ms` : r = 1.000 (very strong)
- `mean_ms` ↔ `p90_ms` : r = 0.999 (very strong)
- `median_ms` ↔ `p90_ms` : r = 0.998 (very strong)
- `mean_ms` ↔ `min_ms` : r = 0.996 (very strong)
- `median_ms` ↔ `min_ms` : r = 0.995 (very strong)
- `p90_ms` ↔ `min_ms` : r = 0.991 (very strong)
- `std_ms` ↔ `max_ms` : r = 0.958 (very strong)
- `p90_ms` ↔ `median_absolute_deviation_ms` : r = 0.916 (very strong)
- `median_ms` ↔ `median_absolute_deviation_ms` : r = 0.901 (very strong)
- `mean_ms` ↔ `median_absolute_deviation_ms` : r = 0.899 (very strong)
- ... +18 more pairs

## Warnings
- 列 'scope' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'parameters' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'counted_flops' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'counted_macs' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'peak_allocated_gpu_bytes' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'cohort' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_path' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_id' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'checkpoint_variant' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'target_class' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 时间序列存在：用折线图 (experiment 作 x 轴，gflops/mean_ms 作 y 轴) + 误差带
- 分类 vs 连续，小样本（每组 n<10）→ **箱线图/小提琴图 + stripplot 叠加原始点**；**避免**只画均值柱状图，会掩盖分布。
- ≥3 个连续变量 → 相关性热力图（['gflops', 'mean_ms', 'std_ms', 'median_ms', 'p90_ms']）或 pairplot 散点矩阵
- 分类维度组合数 = 263424（scope, parameters, counted_flops, counted_macs, attention_matmul_covered, device, hardware, dtype, batch_size, warmup_count, repetition_count, peak_allocated_gpu_bytes, synchronization, cohort, class_strategy, checkpoint_path, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- gflops 高度偏态（skew=-1.87）→ 考虑对数变换或小提琴图代替均值柱图
- median_absolute_deviation_ms 高度偏态（skew=1.02）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。