# 模型环境审计

## 1. 运行环境

| 项目 | 值 |
|---|---|
| python | 3.12.3 |
| platform | Linux-5.15.0-78-generic-x86_64-with-glibc2.35 |
| torch | 2.5.1+cu124 |
| cuda | True |
| gpu | NVIDIA GeForce RTX 4090 |
| gpu_total_gb | 50.864 |
| gpu_free_gb | 50.451 |
| embedding_model | Qwen3-VL-Embedding-2B |
| embedding_dim | 2048 |
| region_cache | 354 x 2048 |
| text_cache | 112 x 2048 |
| region_norm_mean | 1.0 |
| text_norm_mean | 1.0 |
| instruct_model | Qwen3-VL-4B |
| instruct_quantization | none |
| instruct_path | /root/autodl-tmp/aurora_hvrg_20261115/models/Qwen3-VL-4B |

## 2. Qwen3-VL-4B 配置

| 字段 | 值 |
|---|---|
| architectures | ['Qwen3VLForConditionalGeneration'] |
| model_type | qwen3_vl |
| transformers_version | 4.57.0.dev0 |

模型配置为4-bit NF4与确定性生成；本阶段不加载4B、不执行生成，不能据此认证模型已通过结构化输出测试。

修正协议的token上限和单序列成本必须实测；不沿用旧短输出的吞吐量推断新成本。

## 3. Embedding-2B 缓存

region 354 x 2048，text 112 x 2048，dim 2048；与 CDG 使用的缓存逐区域一致（同一编码器、同一指令、同一像素预算）。

## 4. 结论

本阶段只读取模型配置；可加载性和结构化生成须由独立smoke运行验证；解析失败会记录并按固定重试策略处理，不会静默替换。