# 全局视觉理解生成

冻结 Qwen3-VL-4B-Instruct（4-bit NF4）对每张 ASI 原图生成结构化描述；提示词与候选坐标、人工框、类别标签无关。

## 1. 规模与格式

| 项目 | 值 |
|---|---|
| 图像数 | 354 |
| JSON 有效 | 0/354 |
| 平均词数 | 23.2 |
| 运动推断比例 | 0.0000 |

## 2. 示例

- **c_N20091121G220530**：A circular field of view with a central dark region, surrounded by faint, irregularly distributed bright patches and curved streaks, suggesting low-contrast auroral features.
- **c_N20091124G121540**：A single, bright, elongated structure dominates the field of view, with low-contrast background regions. No clear overlapping or crossing arcs are visible. Structure appears continuous along its length but with irregular
- **new50_positive_N0024**：A single, bright, elongated auroral structure dominates the circular field of view, with diffuse background emission and low-contrast regions.

## 3. 限制

描述是否“真实”没有专家真值；本报告只报告格式、显式声明与可观察词频，不把生成文本的自信程度当作正确性。

## 4. 产物

`data/global_captions/global_captions.jsonl`（原始响应）、`global_captions.csv`、`global_captions_audit.csv`。