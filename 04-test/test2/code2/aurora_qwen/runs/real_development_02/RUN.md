# 固定数据的高轮数续训对照

此对照沿用 [第一轮实图试训](../real_development_01/RUN.md)的 8 张开发训练图、优化器状态、训练配置和样本顺序。新版知识卡从推理检索侧接入。这一阶段的结果可与 [扩库后的基座重训](../real_retrain_expanded_01/RUN.md)并列查看。

| 路线 | 从旧检查点继续到 | 累计优化步 | 权重记录 |
|---|---:|---:|---|
| Instruct 4B QLoRA | 第 8 轮 → 第 16 轮 → 第 24 轮 | 72 | [检查点](instruct_24e/checkpoint.json) · [损失](instruct_24e/loss.jsonl) |
| 冻结 Embedding 残差投影 | 第 12 轮 → 第 36 轮 | 144 | [检查点](projection_36e/checkpoint.json) · [损失](projection_36e/loss.jsonl) |
| Embedding 2B LoRA | 第 8 轮 → 第 24 轮 | 24 | [检查点](embedding_24e/checkpoint.json) · [损失](embedding_24e/loss.jsonl) |
