# 推理成本

| 项目 | 值 |
|---|---|
| calls | 4140 |
| seconds | 565.9 |
| input_tokens | 1771884 |
| output_tokens | 145396 |
| peak_gb | 9.72 |
| sec_per_call | 0.137 |

4B 以 BF16 运行在 RTX 4090 上；每次比较输入 2 张候选裁剪，输出四字段短 JSON。