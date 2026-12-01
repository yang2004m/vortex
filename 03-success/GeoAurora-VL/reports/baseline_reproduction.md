# Baseline Reproduction Report（基线复现）

复现方式：**不重跑模型**，直接读取上一阶段缓存的 patch 相似度表 (`results/E3_patch_localization/patch_scores_*.csv`)，用本阶段重新实现的 NMS + Top-K + 评价代码独立计算指标（见 `src/proposals/sliding_windows.py`、`src/evaluation/*.py`）。因此这里检验的是“评价链路”，不是“编码链路”。

## 1. 规范数据划分（事件级 60/20/20）

- 分组键：观测日期（`date_group`）；4 张无时间戳正样本合并为 `undated_seq` 一组；同一日期同时含正负样本时整组进入同一 split。
- 实际规模：{'test_0': 41, 'test_1': 30, 'train_0': 122, 'train_1': 90, 'val_0': 41, 'val_1': 30}
- 旧实验划分：val=109 / test=245（无 train），本次改为 train/val/test = {'train': 212, 'test': 71, 'val': 71}。**下面所有数字都在新划分上重新计算。**

## 2. 复现结果（测试集，规范划分）

| config | pool | n | R@1@.3 | R@5@.3 | R@5@.5 | R@5@.75 | Point@1 | mean IoU@5 | median IoU@5 |
|---|---|---|---|---|---|---|---|---|---|
| B1_T0_A_medium | medium | 30 | 0.4333 | 0.8 | 0.4 | 0.0667 | 0.4667 | 0.4411 | 0.4631 |
| B2_T1bal_C_medium | medium | 30 | 0.4667 | 0.6 | 0.2 | 0.0 | 0.5 | 0.3334 | 0.3428 |
| B3_T1bal_B_medium | medium | 30 | 0.3 | 0.5 | 0.1333 | 0.0 | 0.4 | 0.2899 | 0.2995 |
| B4_T3bal_B_multi | multi | 30 | 0.1 | 0.2 | 0.0333 | 0.0 | 0.1667 | 0.1616 | 0.1059 |
| B5_T0_B_medium | medium | 30 | 0.2667 | 0.6667 | 0.2333 | 0.0333 | 0.3 | 0.3704 | 0.4067 |

## 3. 与上一阶段报告值的差异

| config | metric | previous_split_value | canonical_split_value | delta |
|---|---|---|---|---|
| B1_T0_A_medium | R@5@.3 | 0.771 | 0.8 | 0.029 |
| B2_T1bal_C_medium | Point@1 | 0.505 | 0.5 | -0.005 |
| B4_T3bal_B_multi | R@5@.3 | 0.143 | 0.2 | 0.057 |

差异来源：① 划分不同（新的 test 集更小且按事件分组）；② 本阶段重新实现了 NMS 与 Top-K；③ 上一阶段报告的是“各自最佳配置”的值，而不是同一配置的三个指标——**Best Pointing@1 (0.505) 与 Best Recall@5 (0.771) 来自不同配置**，本报告把它们分列，不再混用。

## 4. 确认的基线结论

- 单尺度 medium（110px）在同配置下优于多尺度池（见 §2 的 B2/B3 与 B4 对比）；
- T0 极简提示在 Recall@5 上仍然最强，v0.2 判别式文本最弱；
- 这些结论在重新划分后依然成立，说明它们不依赖旧的 val/test 划分。
