# 第一轮实图开发试训

[详细实验报告与折线图](EXPERIMENT_REPORT.md)

使用原裁剪工具生成的人工框，结合原图、紧图和宽图进行开发级形态复核。正式待审清单和测试划分保持原样。

## 数据和用途

- 8 张开发训练图，含 2 个可辨回卷候选、3 个可辨折返和 3 个证据不足的候选。样本 111 在开发训练侧。
- 训练导出含 4 条定位记录、8 条候选复核记录和 4 个 Embedding 三元组。定位使用原人工框，复核监督使用本轮观察到的可见亮脊和局部背景。
- 开发验证用 3 张分别对应回卷、折返和证据不足的图。它们均来自既有开发验证划分。验证结论限于这些候选，不作为独立观测事件上的论文结果。

[开发复核清单](development_reviews.jsonl) · [数据导出审计](data/data_policy.json) · [运行用途声明](purpose.json)

## 训练配置

| 适配方法 | 设定 |
|---|---|
| Instruct 4B QLoRA | 8 轮，秩 4，学习率 5e-5，梯度累积 4，最多 224 像素图像长边。首步保存后从检查点继续。 |
| 冻结 Embedding 残差投影 | 12 轮，秩 8，学习率 1e-3，每 3 轮保留检查点。 |
| Embedding 2B LoRA | 8 轮，秩 4，学习率 3e-5，梯度累积 4，每 2 轮保留检查点。 |

## 已完成的训练

| 路线 | 轮数与优化步 | 首轮至末轮平均训练损失 | 权重和日志 |
|---|---:|---:|---|
| Instruct 4B QLoRA | 8 轮 / 24 步 | 3.237798 → 2.061191 | [训练日志](instruct_8e/loss.jsonl) · [检查点记录](instruct_8e/checkpoint.json) |
| 冻结 Embedding 残差投影 | 12 轮 / 48 步 | 0.612506 → 0.000376 | [训练日志](projection_12e/loss.jsonl) · [检查点记录](projection_12e/checkpoint.json) |
| Embedding 2B LoRA | 8 轮 / 8 步 | 0.584704 → 0.387334 | [训练日志](embedding_8e/loss.jsonl) · [检查点记录](embedding_8e/checkpoint.json) |

Instruct 从实图预检的第 1 步恢复，完整日志保留了首步，继续到累计第 24 步。续训时 PyTorch 峰值已分配显存约 4.26 GiB。上述损失来自训练数据。

## 开发对照

| 固定候选 | 本轮目视判读 | 冻结 Instruct | 微调 Instruct |
|---|---|---|---|
| 20060219G032140 | 支持涡旋形态 | 证据不足 | 支持涡旋形态 |
| 20070201G054630 | 折返等其他形态 | 证据不足 | 证据不足 |
| 20051218G064200 | 证据不足 | 证据不足 | 证据不足 |

直接定位使用首个候选对应的原图和一个局部图块。冻结版均输出空框。微调版两次都生成了坐标，但 JSON 结构有误，程序均未接受。离线提取无效输出中的全图坐标后，和原人工框的几何 IoU 约为 0.582。该数字单独记录在格式诊断里，系统有效框数仍为 0。

图搜图只检查了同一个可辨回卷查询，检索库为 2 个正向裁剪和 3 个折返裁剪。三种向量都将两个正向裁剪排在折返前。最佳正例和最佳折返的余弦分差分别为基础向量 0.053、冻结投影 0.743、LoRA 0.088。

[对照总表](development_comparison/summary.json) · [冻结版原始回答](development_comparison/instruct_base.json) · [微调版原始回答](development_comparison/instruct_adapted.json) · [坐标格式诊断](development_comparison/malformed_location_diagnostic.json) · [图像检索得分](development_comparison/image_retrieval.json)
