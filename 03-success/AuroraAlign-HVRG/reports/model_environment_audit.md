# 模型环境审计

## 1. 运行环境

| 项目 | 值 |
|---|---|
| python | 3.10.22 |
| platform | Windows-10-10.0.26200-SP0 |
| torch | 2.5.1+cu124 |
| cuda | True |
| gpu | NVIDIA GeForce RTX 2060 |
| gpu_total_gb | 6.442 |
| gpu_free_gb | 5.355 |
| embedding_model | Qwen3-VL-Embedding-2B |
| embedding_dim | 2048 |
| region_cache | 354 x 2048 |
| text_cache | 112 x 2048 |
| region_norm_mean | 1.0 |
| text_norm_mean | 1.0 |
| instruct_model | Qwen3-VL-4B |
| instruct_quantization | 4bit |
| instruct_path | D:\success\Qwen3-VL-4B |

## 2. Qwen3-VL-4B 配置

| 字段 | 值 |
|---|---|
| architectures | ['Qwen3VLForConditionalGeneration'] |
| model_type | qwen3_vl |
| transformers_version | 4.57.0.dev0 |

模型以 **4-bit NF4** 加载（RTX 2060 6 GB 无法容纳 fp16 4B），推理使用 `do_sample=False`，batch 4；加载与单批生成测试记录在 `logs/`。

**资源限制**：4-bit 4B 的生成速度约 1.4 s/序列（96 tokens，batch 4），完整 354 图 × Top-N × 3 条件的全量生成在单卡 6 GB 上不可行。本项目按 Phase 1 的候选覆盖率先确定预算，并在报告中明确实际生成规模。

## 3. Embedding-2B 缓存

region 354 x 2048，text 112 x 2048，dim 2048；与 CDG 使用的缓存逐区域一致（同一编码器、同一指令、同一像素预算）。

## 4. 结论

模型可加载、可生成结构化描述；解析失败会记录并按固定重试策略处理，不会静默替换。