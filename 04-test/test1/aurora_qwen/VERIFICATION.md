# 本地验证记录

## 实图开发试跑

样本 111 来自已有开发试验，原图为 `c_N20081221G071800.jpg`，人工框为 `[242,210,308,259]`。测试运行使用量化的 Qwen3-VL-Embedding 2B、Qwen3-VL-Instruct 4B 及 Grounding DINO Tiny。目的是验证从本地图像到完整产物的链路，并定位候选排序与复核的错误来源。

| 项目 | 记录 |
|---|---|
| 轻量配置 | 两个定位窗口，最终预算内复核前两个候选 |
| Qwen 直接分支 | 两个图块均输出空框和空短语，DINO 使用固定短语 |
| DINO 合并候选 | 共 8 个。第 6 个 `[244,216,306,256]` 与人工框 IoU 为约 0.767 |
| 预算内复核 | 两个候选均判为证据不足，最终输出 0 框 |
| 第 6 框诊断 | 另行复核，Instruct 仍判证据不足 |
| 用时 | 该次单图运行约 161 秒，包含模型载入、处理和产物写入 |

正式开发运行见 [输入清单](runs/local_smoke_111/00_manifest.json)、[首轮检索](runs/local_smoke_111/01_windows.json)、[全部候选](runs/local_smoke_111/03_candidates.json)、[结果](runs/local_smoke_111/05_result.json) 与 [C006 单独复核](runs/local_smoke_111/diagnostic_C006/result.json)。这张图此前已用于开发，坐标重合用于诊断，物理形态和泛化效果需在独立人工复核数据上评估。

较早的 `runs/local_smoke` 实跑误把缩写样本 111 的观测日期填成 `20081127`。该目录隔离为初次调试记录，以上数字均取自随后使用正确日期的 `runs/local_smoke_111`。

## 工程验证

- 通过 11 项回归检查，覆盖切块边界、坐标往返、三词定位短语、引用校验、跨事件过滤、成组划分、阶段产物与索引复用、AP 口径及断点续训。
- 使用实际 Qwen 处理器和随机初始化的小型 Qwen 模型，验证两套 LoRA 的语言层注入、坐标 SFT token 掩蔽、对比损失梯度，以及适配器保存。
- 在本机 RTX 2060 上，用合成样本分别跑通真实 **2B Embedding** 与 **4B Instruct** 的一个 LoRA 优化步。2B 测试为图文对比，4B 测试包含定位和复核两种请求，记录的 PyTorch 峰值已分配显存为 4.16 GiB。两次均使用 rank 2 和短输入，权重及损失保存在测试缓存。两个适配器均通过重载推理，2B 适配后向量发生变化，4B 生成了回答。 [2B 优化日志](cache/training_smoke/embedding_gpu/loss.jsonl) · [4B 检查点记录](cache/training_smoke/instruct_gpu/checkpoint.json) · [重载检查](cache/training_smoke/reload_check.json)
- 导入 113 张原标注，生成 82 个日期代理组，开发划分为 78 训练、20 验证、15 测试。113 条记录当前均保留待确认状态，产生 0 条正式训练样本。
- 四幅流程图均生成了 300 DPI PNG 和保留文本节点的 SVG，并检查了字形、箭头与排版。

## 断点续训验证

- CPU 投影测试在一轮中间保存，再续训到总第 4 步。最终投影矩阵和每步损失与连续运行完全一致。另用带 Dropout 的测试模型确认恢复了随机状态、梯度累积边界和样本顺序。
- 使用相同合成样本，真实 4B Instruct 与 2B Embedding 分别从第 1 个优化步保存，再从新进程恢复并完成第 2 步。两组的第二段均保留了第一步损失，并分别导出了可用于推理的中间适配器。 [Instruct 续训日志](cache/resume_smoke/instruct-resumed/loss.jsonl) · [Embedding 续训日志](cache/resume_smoke/embedding-resumed/loss.jsonl)
