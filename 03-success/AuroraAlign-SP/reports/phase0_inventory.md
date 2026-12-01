# Phase 0 — 项目继承与全维表示审计（inventory）

本文件只记录**实际文件核对**结果，不引用旧报告的解释。

## 1. 数据

| 项目 | 实测值 |
|---|---|
| 有框正样本 | 150 张（每张 1 框） |
| 非涡旋整图 | 204 张 |
| 正样本日期组 | 93 |
| 外层折 | [0, 1, 2, 3, 4] |
| 样本清单行数 | 354 |

折规模（正/负）：fold0=30, fold0=38, fold1=35, fold1=38, fold2=42, fold2=31, fold3=56, fold3=17, fold4=41, fold4=26

## 2. 文本库与 Embedding

- 文本库：T0, T0_centered, T0_resid, T0_split, T0_wdiff, T1, T1_centered, T1_resid, T1_split, T1_wdiff, T2, T2_centered, T2_resid, T2_split, T2_wdiff, T3, T3_centered, T3_resid, T3_split, T3_wdiff, T3b, T3b_centered, T3b_resid, T3b_split, T3b_wdiff
- embedding 文件 52 个（见 `results/phase0/embedding_inventory.csv`），全部为 2048 维、行 L2 范数 ≈ 1。

## 3. 编码器一致性

- 脚本：`D:\success\GeoAurora-VL\src\semantic\qwen_encoder.py`
- 指令：`Represent the user's input.`（脚本中存在？True）
- min/max pixels：4096 / 1843200

All cached embeddings were produced by the same vendored script, instruction and min/max pixel settings; no embedding from another encoder version is mixed in.

## 4. 模型与预测

- checkpoint 495 个；预测 CSV 1042 个，用于 Phase 0 的“训练后”表示分析。

## 5. 缺失与不可用项

- `annotation_complete` 未知 → AP50 不可计算；
- 无逐框形态子类标签 → 只能做图像级“涡旋/非涡旋”的有监督评价，细粒度形态只能定性分析；
- `original100` 无时间戳 → 归入 `undated_sequence` 组，组内相邻帧可能相关。

这些限制在后续所有报告中沿用，不再重复。