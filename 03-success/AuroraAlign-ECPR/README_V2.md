# ECPR v2

依据 task004.md 重写的隔离实验入口。旧代码与旧结果保留为 legacy，不自动继承其门控结论。配置为 configs/protocol_v2.yaml；所有新结果写入 runs_v2/<run-id>/foldN/{val,test}。

## 运行

```bash
python -m pytest tests -q
python run_v2.py all --run-id smoke-v2 --fold 0 --limit 4
python run_v2.py all --run-id dev-v2 --fold 0
python run_v2.py all --run-id dev-v2 --fold 0 --split test
python run_v2.py summarize --run-id dev-v2
```

--limit 仅作链路验证，自动禁止门控晋级。完整验证集严格采用已有 inner_folds.csv。每个当前评估折用同一个 D8 checkpoint 为其验证和测试图生成候选，禁止拼接其他折 OOF 候选。原数据路径仍由 configs/paths.yaml 管理。

正式运行前应为 foldN_seed0.pt 提供同名 foldN_seed0.provenance.json：

```json
{"checkpoint_sha256": "真实权重文件哈希", "train_image_ids": ["真实训练图像ID"]}
```

训练清单必须来自真实训练记录；缺失时只允许探索性开发验证，不允许通过门控进入测试。不得为了通过门控伪造该文件。

## 流程

prepare 固定候选、平衡度数骨架和 P0–P4 图，保存配置、数据哈希、checkpoint 哈希和代码哈希。P4 轮流选择困难、空间分离、重叠尺度边。probe 对每条边、每种提示执行 AB/BA 两次；全缓存命中不加载模型。缓存记录原图、框、物理 ID、提示全文、文本 ID、模型/processor 文件哈希、版本和推理参数。中断尾行被隔离，失败/截断输出可重试。

analyze 将两次输出映射回物理候选，冲突或 uncertain 弃权，tie 保留低权重。对照包括 D8、按有效度数归一化的胜率、无 D8 先验的零均值 BT、不同正则强度的 BT+D8。BT 使用凸优化并检查收敛。保存逐图 Top-K、NMS/无 NMS 指标、事件 bootstrap、阈值和门控。

四组提示使用相同模板：visual、generic、真实正类科学文本、随机原始文本。随机文本用于内容敏感性分析，不能当作已验证错误知识。当前主比较预先固定 generic；不能在看到验证结果后改成最好的提示再声称预注册有效。知识创新需要额外做匹配文本长度/正负性的反事实并验证，而非只比较两组分布。

教师门控同时检查同一明确偏好子集上超出 D8 的准确率、交换一致性与决定覆盖率。图门控要求开发集事件 bootstrap 的 R@5 差值区间下界超过配置阈值；小样本、smoke、训练来源未核实均禁止通过。门控阈值是本版本明示的工程决策，首次开发运行前固定，不是 task004 强制指定的数值。只在验证集选正则和拒检阈值，测试使用锁定选择。

## 边界

本版本优先交付第一、二批实验的可靠链路。未把学生训练、自动边预算扩展、重新生成 Embedding、其他强基线复现伪装成已完成功能；这些阶段应在教师和图排序通过门控后接入。现有 Embedding 缓存仍是输入，需沿用原审计记录。纯 BT 图内中心化分数的跨图拒检能力有限，其 FPR 只作诊断。summarize 强制要求五个真实测试折，分别给出逐折、宏平均、按图汇总和事件 bootstrap；一次 fold0 开发验证不能替代正式五折或多种子训练。
