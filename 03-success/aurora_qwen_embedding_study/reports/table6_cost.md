# Table 6 — Computational Cost (measured on this machine)

Timings were measured with `src/measure_cost.py` (warm model, no embedding cache, `torch.cuda.synchronize()` around each block).

| item | value |
|---|---|
| model | Qwen3-VL-Embedding-2B |
| parameters | 2,127,532,032 |
| embedding dimension | 2048 |
| dtype | float16 (RTX 2060 has no native bf16) |
| GPU | NVIDIA GeForce RTX 2060 (6.442 GB) |
| peak GPU memory (encoding) | 4.289 GB |
| whole image 440×440 | 0.1423 s/image (batch 1), 0.1092 s/image (batch 2) |
| GT-box crop | 0.0173 s/crop |
| 64×64 patch | 0.01305 s/patch |
| 110×110 patch | 0.01864 s/patch |
| 176×176 patch | 0.03719 s/patch |
| text | 0.0082 s/text |
| text bank (156 texts) | 1.279 s |
| windows per image (small/medium/large) | 165 / 49 / 16 = 230 |
| patch encoding per image (local windows) | 3.662 s |
| patch encoding per image (local + 2× context) | 7.324 s |
| measured end-to-end patch pipeline | 8.00 s/image (28.1 min for 210 images) |
| patches encoded in total | small 34582, medium 10290, large 3360 |
