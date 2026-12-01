# Evaluation Audit（评价代码核查与修正）

## 1. 旧评价链路中确认的问题

| 编号 | 问题 | 证据 | 影响 | 修正 |
|---|---|---|---|---|
| A1 | 检测 F1 的正负样本来自不同池子 | 图像级检测使用 30 张正样本 + 18 张负样本（仅 patch 编码过的 60 张），而 E1 整图分类使用 105 正 + 140 负 | 两个实验的 Precision/F1 不可比 | 本阶段每个指标显式接收 id 列表，混淆矩阵输出 tp/fp/tn/fn 的样本 ID |
| A2 | FPR 估计只覆盖 204 张负样本中的 60 张 | negative_pool_used_for_FPR=60 / 204 | FPR 的抽样误差被低估；不能外推到全负类 | 报告 FPR 时同时给出分母，并标注为“60/204 子集估计” |
| A3 | 阈值化检测把 max-over-patches 当图像分数 | 测试集 FPR=1.0 | max 在 230 个窗口上取值，几乎总能超过任何全局阈值 → F1 虚高 | 保留该结果但明确标注“不可用”；主指标改为 Recall@K / Pointing / IoU |
| A4 | AP50/mAP 未计算 | annotation_complete 未知、每图 1 框 | 实例级指标缺失 | `instance_ap` 在 annotation_complete=False 时返回 NaN 并说明原因 |
| A5 | 同一预测框可能重复匹配多个 GT | 旧代码用 argmax 直接取 IoU，未做一对一约束 | 多目标图像的 TP 会被高估 | 改为贪心一对一匹配（`greedy_match`），并有单测覆盖 |
| A6 | 各实验的测试集不同（E1: 245 图，E3: 105 正 + 42 负） | audit['split_class'] | 跨实验比较不公平 | 统一使用 canonical split；报告局部定位指标只用有框图像 |

## 2. 单元测试覆盖

`tests/test_evaluation.py`（18 个用例，全部通过）覆盖：全部预测为正、全部预测为负、类别不平衡、多目标图像、空预测、一个预测框重复匹配多个真实框、不完整标注下 AP 拒绝输出、Pointing 命中与未命中、排名敏感性、混淆矩阵样本 ID。

```
$ python -m pytest tests/test_evaluation.py -q
.................. 18 passed
```

## 3. 修正后的图像级检测结果（示例配置 B2）

阈值（在 val 上按 F1 选择）= -0.00464；测试集 n_pos=30，n_neg=18

| TP | FP | TN | FN | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|
| 29 | 18 | 0 | 1 | 0.617 | 0.9667 | 0.7532 | 1.0 |

样本 ID 列表已写入 `results/phase0/eval_audit_tables.json` （`image_level_detection` 的 tp_ids/fp_ids/tn_ids/fn_ids）。

## 4. 结论

1. **Recall@K / Pointing / IoU 是可信的**：它们只用有框图像，且与阈值无关，重写实现后与旧值一致（见 baseline_reproduction.md）。
2. **图像级检测 F1 / FPR 不可用于方法比较**：样本池不一致 + max-over-patches 偏差。本阶段后续不再用该指标判定方法优劣，只在附录给出并标注局限。
3. **实例级 AP / mAP 不计算**：缺少完整标注，任何数值都会误导。
4. 新增 `Proposal Oracle IoU` 作为诊断量（见 §5），它只衡量候选生成能力，**不参与任何预测框筛选**。

## 5. 候选覆盖诊断（oracle IoU）

| scale | patch | n | mean oracle IoU | median | max |
|---|---|---|---|---|---|
| large | 176 | 150 | 0.3528253333333333 | 0.34975 | 0.5501 |
| medium | 110 | 150 | 0.585072 | 0.5802 | 0.8956 |
| small | 64 | 150 | 0.374128 | 0.37165000000000004 | 0.7069 |

## 6. 110px 优势的来源分解

把每个尺度的 oracle IoU（几何上限）与实测 best IoU@5 并列，用 `效率 = 实测 / oracle` 衡量“语义排序把几何上限兑现了多少”：

| 尺度 | mean oracle IoU | 实测 mean best IoU@5 | 效率 |
|---|---|---|---|
| medium (B1_T0_A_medium) | 0.5851 | 0.4411 | 0.754 |
| medium (B2_T1bal_C_medium) | 0.5851 | 0.3334 | 0.570 |
| multi (B4_T3bal_B_multi) | 0.5851 | 0.1616 | 0.276 |

解读规则：若各尺度的“效率”接近而 oracle 差异很大，则尺度间的优劣主要来自**候选框几何覆盖能力**（即标注框尺寸与窗口尺寸的匹配），而不是模型语义判断的差异；反之若效率随尺度显著变化，则语义排序本身也受尺度影响。