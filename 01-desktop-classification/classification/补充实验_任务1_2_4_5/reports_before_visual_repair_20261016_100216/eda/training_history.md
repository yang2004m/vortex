# Data profile: <DataFrame>

**Shape:** 1200 rows × 45 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `epoch` | continuous | 1200 | 0 | mean=50.5, sd=28.9, range=[1, 100], skew=0.00 (approximately symmetric) |
| `used_lr` | continuous | 1200 | 0 | mean=5.05e-05, sd=3.54e-05, range=[2.47e-08, 0.0001], skew=-0.01 (approximately symmetric); -> log axis |
| `next_lr` | continuous | 1200 | 0 | mean=4.95e-05, sd=3.54e-05, range=[0, 0.0001], skew=0.01 (approximately symmetric) |
| `best_so_far` | boolean | 1200 | 0 | 2 levels: 0(926), 1(274); min_group_n=274 |
| `best_epoch` | continuous | 1200 | 0 | mean=46.5, sd=28.6, range=[1, 100], skew=-0.00 (approximately symmetric) |
| `amp_retries` | ordinal | 1200 | 0 | 4 levels: 0(928), 1(237), 2(34), 3(1); min_group_n=1 |
| `total_amp_retries` | continuous | 1200 | 0 | mean=13.8, sd=6.85, range=[2, 29], skew=0.05 (approximately symmetric) |
| `amp_scale` | ordinal | 1200 | 0 | 5 levels: 8192.0(552), 16384.0(506), 4096.0(96), 2048.0(23), 32768.0(23); min_group_n=23 |
| `duration_seconds` | continuous | 1200 | 0 | mean=99.9, sd=16.2, range=[76, 128], skew=-0.23 (approximately symmetric) |
| `sample_order_sha256` | text | 1200 | 0 |  |
| `augmentation_schedule_sha256` | text | 1200 | 0 |  |
| `train_samples` | ordinal | 1200 | 0 | 1 levels: 4380(1200); min_group_n=1200 |
| `train_correct` | continuous | 1200 | 0 | mean=3.06e+03, sd=494, range=[2.22e+03, 4.13e+03], skew=0.33 (approximately symmetric) |
| `train_accuracy` | continuous | 1200 | 0 | mean=0.698, sd=0.113, range=[0.506, 0.944], skew=0.33 (approximately symmetric) |
| `train_precision` | continuous | 1200 | 0 | mean=0.782, sd=0.0949, range=[0.564, 0.961], skew=-0.16 (approximately symmetric) |
| `train_recall` | continuous | 1200 | 0 | mean=0.631, sd=0.144, range=[0.368, 0.94], skew=0.24 (approximately symmetric) |
| `train_f1` | continuous | 1200 | 0 | mean=0.695, sd=0.124, range=[0.486, 0.949], skew=0.24 (approximately symmetric) |
| `train_macro_f1` | continuous | 1200 | 0 | mean=0.697, sd=0.114, range=[0.502, 0.943], skew=0.31 (approximately symmetric) |
| `train_balanced_accuracy` | continuous | 1200 | 0 | mean=0.707, sd=0.109, range=[0.503, 0.944], skew=0.27 (approximately symmetric) |
| `train_loss` | continuous | 1200 | 0 | mean=0.518, sd=0.132, range=[0.154, 0.726], skew=-0.80 (moderately skewed) |
| `val_samples` | ordinal | 1200 | 0 | 1 levels: 1095(1200); min_group_n=1200 |
| `val_correct` | continuous | 1200 | 0 | mean=711, sd=94.6, range=[461, 893], skew=0.03 (approximately symmetric) |
| `val_accuracy` | continuous | 1200 | 0 | mean=0.649, sd=0.0864, range=[0.421, 0.816], skew=0.03 (approximately symmetric) |
| `val_precision` | continuous | 1200 | 0 | mean=0.79, sd=0.081, range=[0.577, 1], skew=-0.59 (moderately skewed) |
| `val_recall` | continuous | 1200 | 0 | mean=0.559, sd=0.185, range=[0.00315, 1], skew=-0.53 (moderately skewed); outliers=13 (IQR); -> log axis |
| `val_f1` | continuous | 1200 | 0 | mean=0.631, sd=0.147, range=[0.00627, 0.834], skew=-1.30 (highly skewed); outliers=22 (IQR); -> log axis |
| `val_macro_f1` | continuous | 1200 | 0 | mean=0.637, sd=0.104, range=[0.299, 0.813], skew=-0.49 (approximately symmetric); outliers=13 (IQR) |
| `val_balanced_accuracy` | continuous | 1200 | 0 | mean=0.667, sd=0.0799, range=[0.494, 0.818], skew=0.05 (approximately symmetric) |
| `val_roc_auc` | continuous | 1200 | 0 | mean=0.728, sd=0.0869, range=[0.546, 0.884], skew=0.02 (approximately symmetric) |
| `val_loss` | continuous | 1200 | 0 | mean=0.595, sd=0.0513, range=[0.485, 0.867], skew=0.42 (approximately symmetric); outliers=11 (IQR) |
| `result_directory` | categorical | 1200 | 0 | 12 levels: D:\CodexExperiments\classification\20261014_tasks1245\training\channel_only\seed_0026(100), D:\CodexExperiments\classification\20261014_tasks1245\training\channel_only\seed_0042(100), D:\CodexExperiments\classification\20261014_tasks1245\training\channel_only\seed_2026(100), D:\CodexExperiments\classification\20261014_tasks1245\training\parallel_spatial_channel\seed_0026(100), D:\CodexExperiments\classification\20261014_tasks1245\training\parallel_spatial_channel\seed_0042(100) +7 more; min_group_n=100 |
| `cohort` | categorical | 1200 | 0 | 1 levels: new_training(1200); min_group_n=1200 |
| `class_strategy` | categorical | 1200 | 0 | 1 levels: not_applicable(1200); min_group_n=1200 |
| `checkpoint_path` | datetime | 1200 | 0 | ? → ? |
| `checkpoint_id` | categorical | 1200 | 0 | 1 levels: unknown(1200); min_group_n=1200 |
| `checkpoint_variant` | categorical | 1200 | 0 | 4 levels: channel_only(300), parallel_spatial_channel(300), spatial_channel(300), spatial_only(300); min_group_n=300 |
| `target_class` | boolean | 0 | 1200 (100%) | 0 levels: ; min_group_n=0 |
| `image_size` | boolean | 0 | 1200 (100%) | 0 levels: ; min_group_n=0 |
| `input_signature` | categorical | 1200 | 0 | 1 levels: null(1200); min_group_n=1200 |
| `condition_config` | boolean | 0 | 1200 (100%) | 0 levels: ; min_group_n=0 |
| `experiment` | datetime | 1200 | 0 | ? → ? |
| `variant` | categorical | 1200 | 0 | 4 levels: channel_only(300), parallel_spatial_channel(300), spatial_channel(300), spatial_only(300); min_group_n=300 |
| `seed` | ordinal | 1200 | 0 | 3 levels: 26(400), 42(400), 2026(400); min_group_n=400 |
| `total_epochs` | ordinal | 1200 | 0 | 1 levels: 100(1200); min_group_n=1200 |
| `source_file` | categorical | 1200 | 0 | 12 levels: D:\CodexExperiments\classification\20261014_tasks1245\training\channel_only\seed_0026\epoch_metrics.csv(100), D:\CodexExperiments\classification\20261014_tasks1245\training\channel_only\seed_0042\epoch_metrics.csv(100), D:\CodexExperiments\classification\20261014_tasks1245\training\channel_only\seed_2026\epoch_metrics.csv(100), D:\CodexExperiments\classification\20261014_tasks1245\training\parallel_spatial_channel\seed_0026\epoch_metrics.csv(100), D:\CodexExperiments\classification\20261014_tasks1245\training\parallel_spatial_channel\seed_0042\epoch_metrics.csv(100) +7 more; min_group_n=100 |

## Group structure
- Grouped by: `variant`, `cohort`, `class_strategy`
- Number of groups: 4
- Group size: min=300, median=300, max=300

## Correlations (Pearson, sorted by |r|)
- `train_correct` ↔ `train_accuracy` : r = 1.000 (very strong)
- `val_correct` ↔ `val_accuracy` : r = 1.000 (very strong)
- `used_lr` ↔ `next_lr` : r = 1.000 (very strong)
- `train_correct` ↔ `train_macro_f1` : r = 1.000 (very strong)
- `train_accuracy` ↔ `train_macro_f1` : r = 1.000 (very strong)
- `train_correct` ↔ `train_balanced_accuracy` : r = 0.999 (very strong)
- `train_accuracy` ↔ `train_balanced_accuracy` : r = 0.999 (very strong)
- `train_macro_f1` ↔ `train_balanced_accuracy` : r = 0.998 (very strong)
- `epoch` ↔ `used_lr` : r = -0.993 (very strong)
- `epoch` ↔ `next_lr` : r = -0.993 (very strong)
- ... +243 more pairs

## Warnings
- 列 'amp_retries' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。
- 列 'target_class' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'image_size' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。
- 列 'condition_config' 缺失率 100% — 画图前考虑是否填补、剔除、或在图注中交代。

## Chart suggestions (preliminary)
- 时间序列存在：用折线图 (checkpoint_path 作 x 轴，epoch/used_lr 作 y 轴) + 误差带
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['epoch', 'used_lr', 'next_lr', 'best_epoch', 'total_amp_retries']）或 pairplot 散点矩阵
- 分类维度组合数 = 276480（best_so_far, amp_retries, amp_scale, train_samples, val_samples, result_directory, cohort, class_strategy, checkpoint_id, checkpoint_variant, target_class, image_size, input_signature, condition_config, variant, seed, total_epochs, source_file 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- used_lr 跨数个量级（2.47e-08 ~ 0.0001）→ 用对数 y 轴
- val_recall 跨数个量级（0.00315 ~ 1）→ 用对数 y 轴
- val_f1 跨数个量级（0.00627 ~ 0.834）→ 用对数 y 轴

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。