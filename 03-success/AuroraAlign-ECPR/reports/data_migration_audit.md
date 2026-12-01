# 数据迁移与模型审计

| 项目 | 数量 |
|---|---|
| 图像存在 | 354 |
| sha256 一致 | 354 |
| sha256 不一致 | 0 |

| 模型 | 权重文件数 | GB | 路径 |
|---|---|---|---|
| Qwen3-VL-4B-Instruct | 2 | 8.88 | /root/autodl-tmp/models/Qwen3-VL-4B-Instruct |
| Qwen3-VL-Embedding-2B | 1 | 4.26 | /root/autodl-tmp/models/Qwen3-VL-Embedding-2B |

## 说明

- 图像按 basename 映射到服务器路径，sha256 与源清单逐张比对；
- 五折划分直接从审计清单复制，未重新随机划分；
- 两个 Qwen 模型均从 ModelScope 下载到服务器，权重只读；
- Embedding-2B 只使用既有缓存，没有用不同 instruction 重新编码。