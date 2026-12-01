# 全局条件 Patch 描述

条件 `H`：冻结 4B 生成，候选描述缓存带 image/proposal/box/rho/prompt/global 版本键。

## 1. 统计

| 项目 | 值 |
|---|---|
| 描述数 | 750 |
| JSON 有效 | 0/750 |
| 平均词数 | 19.8 |
| 不确定表述比例 | 0.0053 |
| 平均缺字段 | 11.00 |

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

- **new50_positive_N0001**：A single, high-contrast, curved bright structure with smooth, continuous arc-like morphology.
- **new50_positive_N0001**：A single, high-contrast, curved bright structure with smooth, continuous arcs and minimal visible bending or local returns.
- **new50_positive_N0001**：A single, curved bright structure with smooth, continuous illumination, appearing as a single arc without visible breaks or returns.

## 4. 解释边界

字段来自 4B 的自由文本，未与专家形态真值核对；只能用于与 L/C/H 的相对比较，不能作为“模型正确识别了 Hook/Curl”的证据。
