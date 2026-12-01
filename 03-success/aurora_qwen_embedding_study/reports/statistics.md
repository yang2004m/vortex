# 统计分析（统计口径与不确定性）

## 1. Bootstrap 置信区间

重采样单位为**观测日期组**（146/150 张正样本可解析日期；4 张无时间戳的图像各自成组），2000 次重采样，取 2.5%/97.5% 分位。

注意：下表的均值是**事件组等权均值**（先对每组求均值，再对组求均值），因此与 `table4_localization.md` 中的逐图均值（如 T0/A/medium 的 0.4485）略有差异；两者口径不同但结论一致。

| strategy | method | pool | mean best IoU@5 | CI95 low | CI95 high | n_img | n_event |
|---|---|---|---|---|---|---|---|
| T0 | A_pos_max | medium | 0.455 | 0.4076 | 0.4996 | 105 | 64 |
| T0 | A_pos_topk | medium | 0.4405 | 0.3933 | 0.4865 | 105 | 64 |
| T0 | C_prototype | medium | 0.4324 | 0.3896 | 0.4741 | 105 | 64 |
| T0 | B_contrastive_topk | medium | 0.4315 | 0.3892 | 0.4731 | 105 | 64 |
| T0 | B_contrastive_max | medium | 0.4179 | 0.3706 | 0.4619 | 105 | 64 |
| T1_balanced | A_pos_max | medium | 0.4162 | 0.371 | 0.4588 | 105 | 64 |
| T1 | A_pos_max | medium | 0.4162 | 0.371 | 0.4588 | 105 | 64 |
| T1_balanced | B_contrastive_max | medium | 0.4099 | 0.3634 | 0.4549 | 105 | 64 |
| T1_balanced | C_prototype | medium | 0.4078 | 0.3615 | 0.4497 | 105 | 64 |
| T0 | A_pos_max | multi | 0.4017 | 0.3659 | 0.4383 | 105 | 64 |
| T1_balanced | C_prototype | multi | 0.3982 | 0.3523 | 0.4418 | 105 | 64 |
| T1_balanced | A_pos_topk | medium | 0.3955 | 0.3471 | 0.4411 | 105 | 64 |
| T1 | A_pos_topk | medium | 0.3955 | 0.3471 | 0.4411 | 105 | 64 |
| T1 | C_prototype | medium | 0.3881 | 0.3418 | 0.432 | 105 | 64 |
| T2 | A_pos_max | medium | 0.3877 | 0.3424 | 0.4304 | 105 | 64 |
| T2_balanced | A_pos_max | medium | 0.3877 | 0.3424 | 0.4304 | 105 | 64 |
| T0 | A_pos_topk | multi | 0.3877 | 0.3532 | 0.4233 | 105 | 64 |
| T0 | C_prototype | multi | 0.3865 | 0.3479 | 0.4237 | 105 | 64 |
| T0 | B_contrastive_topk | multi | 0.386 | 0.3455 | 0.4261 | 105 | 64 |
| T3 | A_pos_max | medium | 0.384 | 0.3379 | 0.4274 | 105 | 64 |

## 2. 配对比较

共 45 组配对比较，其中 34 组在 McNemar 检验下 p<0.05。完整结果见 `results/ablation/paired_comparisons.csv`。


## 3. 失败模式与统计口径的限制

- 标注框为**单框**且 `annotation_complete` 未知，因此 Recall@K 是图像级指标，多涡旋图像的实例级召回无法可靠计算。
- 正样本的 4 张 `001–004.jpg` 没有时间戳，事件分组退化为单图分组。
- 负类（`data/0`）标签来自原数据集目录约定，未经逐张人工复核。

