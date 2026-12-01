# 基线复现（Phase 0b）

E0 冻结 Qwen、E1 图像 Adapter、E2 双端 Adapter、E3 非语言类别原型；五折 × 3 seeds，超参数只在内层验证事件上选择。

## 1. CDG 基线（5 折 × 3 seeds）

| 方法 | R@5@0.5 | Mean IoU@5 | FPR | Region AUC |
|---|---|---|---|---|
| E0 | 0.2109 | 0.3420 | 0.4311 | n/a |
| E1 | 0.4158 | 0.4954 | 0.3032 | 0.9955 |
| E2 | 0.4300 | 0.5014 | 0.2724 | 0.9944 |
| E3 | 0.4635 | 0.5087 | 0.2371 | 0.9954 |

## 2. 与 CSDM 参考数字的差异

| CDG | CSDM | 指标 | CDG | CSDM | 差值 |
|---|---|---|---|---|---|
| E1 | D0 | recall@5_iou0.5 | 0.4158 | 0.3802 | +0.0356 |
| E1 | D0 | mean_best_iou@5 | 0.4954 | 0.4720 | +0.0234 |
| E1 | D0 | fpr | 0.3032 | 0.5175 | -0.2143 |
| E2 | D1 | recall@5_iou0.5 | 0.4300 | 0.4697 | -0.0397 |
| E2 | D1 | mean_best_iou@5 | 0.5014 | 0.5014 | +0.0000 |
| E2 | D1 | fpr | 0.2724 | 0.2752 | -0.0028 |
| E3 | D8 | recall@5_iou0.5 | 0.4635 | 0.4941 | -0.0306 |
| E3 | D8 | mean_best_iou@5 | 0.5087 | 0.5149 | -0.0062 |
| E3 | D8 | fpr | 0.2371 | 0.2643 | -0.0272 |

最大绝对差 = 0.2143，全部来自 FPR；R@5@0.5 最大差 0.0397、Mean IoU 最大差 0.0234。冻结基线 E0 与 CSDM M0 **逐位一致**（R@5@0.5 = 0.2109，Mean IoU = 0.3420）。E1–E3 使用 CDG 自己的简化训练器（CE + selective alignment，lr 网格），与 CSDM 的训练器在实现与选参上不同，因此差异属于训练实现/内层选参，而不是评价协议；所有 CDG 方法共享同一训练器与同一评价代码。FPR 只由 33 个内层事件选阈值，波动大，仅作描述。

## 3. 结论

CDG 的基线规模与 CSDM 一致；后续任何差分模块的收益或损失不能归因于评价协议变化。

## 4. 产物

- `results/phase0b/runs.csv`、`baseline_summary.csv`、`comparison_with_csdm.csv`；
- `checkpoints/baseline/<method>/fold*_seed*.pt`；
- `predictions/<method>/fold*_seed*.csv`（每图全部候选分数）。