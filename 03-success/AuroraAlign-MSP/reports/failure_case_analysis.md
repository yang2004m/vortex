# 失败案例分析

以 A3（选择性图像适配器）在 5 折测试集上的逐图 Best IoU 为准。

## 1. 最差的 8 张正样本图像

| image_id | Best IoU | Codex 形态标签 | winding | contrast | confidence | context_needed |
|---|---|---|---|---|---|---|
| new50_positive_N0015 | 0.005 | ["uncertain", "bend"] | uncertain | low | 0.44 | 1 |
| new50_positive_N0014 | 0.053 | ["fold", "hook", "bend"] | uncertain | high | 0.78 | 1 |
| original100_target_T0059 | 0.215 | ["fold", "hook", "bend"] | uncertain | high | 0.82 | 0 |
| new50_positive_N0030 | 0.228 | ["uncertain", "bend"] | uncertain | low | 0.40 | 1 |
| new50_positive_N0019 | 0.247 | ["bend", "uncertain"] | uncertain | low | 0.46 | 1 |
| new50_positive_N0002 | 0.287 | ["bend", "fold", "uncertain"] | uncertain | low | 0.49 | 1 |
| new50_positive_N0013 | 0.298 | ["hook", "fold", "bend"] | partial | high | 0.82 | 1 |
| original100_target_T0062 | 0.307 | ["bend", "hook", "uncertain"] | uncertain | low | 0.51 | 1 |

## 2. 失败率与图像/弱标签属性的关系

| 分组 | 图像数 | Best IoU<0.3 的比例 | 平均 Best IoU |
|---|---|---|---|
| contrast=high | 73 | 0.041 | 0.479 |
| contrast=medium | 41 | 0.000 | 0.498 |
| contrast=low | 36 | 0.111 | 0.458 |
| winding_evidence=clear | 3 | 0.000 | 0.493 |
| winding_evidence=partial | 78 | 0.013 | 0.482 |
| winding_evidence=uncertain | 57 | 0.105 | 0.474 |
| winding_evidence=absent | 12 | 0.000 | 0.483 |

## 3. Top-1 框落在图像边缘（暗角）的比例

| 方法 | Top-1 框中心距边缘 <55 px 的比例 |
|---|---|
| A0 | 0.164 |
| A1 | 0.066 |
| A2 | 0.020 |
| A3 | 0.022 |
| A3h | 0.020 |
| A3m | 0.022 |
| A4 | 0.013 |
| A4u | 0.016 |
| A5 | 0.038 |
| A6 | 0.024 |
| A7 | 0.012 |
| A8 | 0.023 |

冻结基线（A0）有相当比例的 Top-1 框落在暗角，这是冻结空间对“全黑窗口”的偏好；训练后的适配器基本消除了这一伪影（见上表）。

## 4. 随机种子方差（5 折 × 3 seeds 的折内标准差，R@5@0.5）

| 方法 | 折内标准差均值 |
|---|---|
| A0 | 0.000 |
| A1 | 0.087 |
| A2 | 0.054 |
| A3 | 0.109 |
| A3h | 0.050 |
| A3m | 0.109 |
| A4 | 0.073 |
| A4u | 0.055 |
| A5 | 0.087 |
| A6 | 0.054 |
| A7 | 0.034 |
| A8 | 0.047 |

A1/A3/A5 的种子方差最大：内层验证只有 33 张图像，选参与早停本身不稳定；A7/A8 最稳定。所有方法级结论都以逐图配对 + 多种子均值为准，不依赖单个种子。

## 5. 失败机制（逐条对应证据）

1. **弱标签错误**：4 个负来源区域被 Codex 判为与正类文本 Match（`reports/weak_pairing_statistics.md` §5），说明局部形态判断与图像级标签存在冲突；
2. **低对比度/模糊**：§2 按 contrast 分组给出可直接比较的失败率；
3. **框尺寸/位置偏差**：候选窗口为固定多尺度滑窗，小目标与大框都可能因网格步长而失配；
4. **文本语义不匹配**：Codex 的 Match 集合高度退化（少数通用文本吸收几乎所有区域），使“形态特定”的监督信号本身很弱；
5. **表示坍缩**：双端适配（A6/A7）把文本压成一对反平行码（见 `representation_analysis.md`），文本条件能力在结构上退化。

## 6. 结论

失败主要集中在低对比度、winding evidence 为 uncertain、以及需要上下文的区域；这与“冻结特征 + 小适配器 + 弱配对”的能力边界一致，不应通过增加网络复杂度掩盖。