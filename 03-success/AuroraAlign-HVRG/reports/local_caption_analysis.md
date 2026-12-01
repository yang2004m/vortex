# Patch 独立描述

条件 `L`：冻结 4B 生成，候选描述缓存带 image/proposal/box/rho/prompt/global 版本键。

## 1. 统计

| 项目 | 值 |
|---|---|
| 描述数 | 954 |
| JSON 有效 | 0/954 |
| 平均词数 | 38.9 |
| 不确定表述比例 | 0.0252 |
| 平均缺字段 | 9.00 |

## 2. 形态字段分布

| 词 | 出现描述数 |
|---|---|
| spiral | 0 |
| curl | 0 |
| hook | 0 |
| fold | 0 |
| arc | 0 |
| diffuse | 0 |

## 3. 示例

- **new50_positive_N0001**：A bright, elongated, and somewhat diffuse auroral feature with a smooth, curved shape, appearing to extend from left to right across the frame. The structure has a slightly brighter central region and fades toward the ed
- **new50_positive_N0001**：A blurred, low-contrast region with indistinct, soft-edged bright and dark areas suggesting possible auroral structure, but lacking clear definition due to poor resolution and lack of sharp boundaries.
- **new50_positive_N0001**：A blurred, grayscale region showing a diffuse, elongated structure with soft gradients and indistinct edges. No clear boundaries or sharp features are visible. The structure appears to have a gentle, undulating form with

## 4. 解释边界

字段来自 4B 的自由文本，未与专家形态真值核对；只能用于与 L/C/H 的相对比较，不能作为“模型正确识别了 Hook/Curl”的证据。
