# Annotation Quality Report（目标框质量审查）

审查对象：150 个人工确认涡旋框（全部 440×440，单框/图）。

## 1. 框几何统计

| 指标 | 值 |
|---|---|
| 宽度中位数 | 107.23950000000002 |
| 高度中位数 | 103.487 |
| 面积中位数(px²) | 11021.506646000002 |
| 面积占比中位数 | 0.056929269865702486 |
| 面积占比 min/max | 0.0123 / 0.0970 |
| 长宽比中位数 | 1.0406770410323452 |
| 长宽比 p05/p95 | 0.93 / 1.17 |
| 框中心距图像中心(px) 中位数 | 45.503323148917175 |
| 框中心距视场中心（归一化）中位数 | 0.21978315714288177 |
| 贴图像边界框数 | 1 |
| 靠近视场边缘框数 | 0 |

## 2. 质量标记（provisional labels）

| 标记 | 数量 |
|---|---|
| 部分卷绕臂可能超出图像/贴边 | 1 |
| 小尺度结构（Curl） | 5 |

统一标注规范（本阶段沿用并记录）：涡旋框应覆盖一个可辨识的局部卷绕结构，包括主要卷绕臂与关联核心，但不应无原则包含整条延伸极光弧。

**无法完成专家复核的声明**：本工作区没有极光形态学专家可参与复核，因此这 150 个框保持 `provisional_ground_truth` 状态。它们是“既有模型候选框 + 人工确认”的产物（`annotation_provenance` 明示），不是独立盲标真值；`annotation_complete` 与 `morphology_label` 字段全部为空。

- `annotation_complete` 未知 → 无法排除漏标，实例级 AP 不可计算；
- `morphology_label` 为空 → 不能按 Spiral/Curl/Fold 分组；
- 因此所有需要“完整标注”的指标在 `src/evaluation/localization_metrics.py::instance_ap` 中被显式拒绝（返回 NaN 并给出原因），而不是给出一个看似可信的数字。

## 3. 可导入的复核数据

`data/annotations/annotation_review_import.csv` 提供 image_id、图像路径、xyxy、quality_flag（`valid` / `needs_review`）与 flags，可直接导入 Label Studio 或转换为 CVAT XML。

建议的复核流程：先复核 `needs_review` 子集（贴边/近视场边缘/小框/长宽比异常），再抽取 10% 的 `valid` 样本做一致性检查。
