# 失败案例

以 D2（固定公共子空间 + 可学习谱权重）的逐图 Best IoU 为准；失败定义：该图在 3 个种子上的平均 Best IoU < 0.05。

| image_id | Best IoU | Codex 形态标签 | winding | contrast | conf |
|---|---|---|---|---|---|
| new50_positive_N0035 | 0.000 | ["bend", "fold", "uncertain"] | uncertain | low | 0.51 |
| original100_target_T0098 | 0.000 | ["bend", "fold", "uncertain"] | uncertain | low | 0.50 |
| original100_target_T0048 | 0.000 | ["fold", "hook", "bend"] | uncertain | high | 0.82 |
| new50_positive_N0014 | 0.000 | ["fold", "hook", "bend"] | uncertain | high | 0.78 |
| original100_target_T0021 | 0.000 | ["bend", "fold", "uncertain"] | uncertain | low | 0.57 |
| original100_target_T0034 | 0.000 | ["fold", "bend", "hook"] | partial | medium | 0.76 |
| new50_positive_N0030 | 0.003 | ["uncertain", "bend"] | uncertain | low | 0.40 |
| original100_target_T0095 | 0.021 | ["fold", "bend", "hook"] | partial | medium | 0.76 |

## 各方法的近零命中率

| 方法 | 正样本图像数 | Best IoU<0.05 的比例 | Best IoU≥0.3 的比例 |
|---|---|---|---|
| D0 | 150 | 0.013 | 0.960 |
| D2 | 150 | 0.060 | 0.680 |
| D3 | 150 | 0.013 | 0.927 |
| D4 | 150 | 0.053 | 0.660 |
| D6 | 150 | 0.000 | 0.960 |
| D7s | 150 | 0.007 | 0.967 |
| D8 | 150 | 0.007 | 0.953 |

D2 有大量正样本完全落空（Best IoU≈0），而 D0/D6/D7s/D8 的近零命中率明显更低；这与 D2 的公共能量被大幅压缩、残差方向又缺乏类别信息一致（见 `results/phase5/component_task_value.csv`）。

## 机制

1. **候选集上限**：IoU Oracle ≈ 0.59–0.61（逐折），任何方法都不可能超过；
2. **弱标签冲突**：负来源区域被判为 Match，训练信号与图像级标签矛盾；
3. **低对比度/需要上下文**：失败样本多集中在 low contrast 与 uncertain winding；
4. **谱映射方向错误**：Phase 2/5 显示抑制公共方向会破坏定位，D2 的谱权重若偏离 0 即可能造成 Best IoU 归零。

## 产物

- `results/phase7/per_image_metrics.csv`；`figures/F10_cases.png`。