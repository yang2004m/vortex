# Phase 0 — 环境与数据迁移审计

本项目在 48GB 云服务器上运行；Windows 工程只读。

## 1. 环境

| 项目 | 值 |
|---|---|
| hostname | autodl-container-273hrqft4j-69e083b2 |
| platform | Linux-5.15.0-78-generic-x86_64-with-glibc2.35 |
| python | 3.12.3 |
| torch | 2.5.1+cu124 |
| cuda_available | True |
| gpu | NVIDIA GeForce RTX 4090 |
| gpu_total_gb | 50.86 |
| transformers | 4.57.1 |
| cuda | 12.4 |
| vllm | None |

## 2. 数据

| 项目 | 值 |
|---|---|
| regions | 354 |
| positive | 150 |
| negative | 204 |
| texts | 112 |
| candidates | 81352 |
| images | 354 |
| fold_sizes | {0: 68, 1: 73, 2: 73, 3: 73, 4: 67} |
| sha_cross_fold | 0 |
| dup_sha | 0 |

## 3. D8 基线（各折测试）

| fold | 正图 | 负图 | R@5@0.5 | Mean IoU | FPR |
|---|---|---|---|---|---|
| 0.0 | 38.0 | 30.0 | 0.3158 | 0.4891 | 0.3000 |
| 1.0 | 38.0 | 35.0 | 0.5000 | 0.5006 | 0.3143 |
| 2.0 | 31.0 | 42.0 | 0.4194 | 0.5158 | 0.2381 |
| 3.0 | 17.0 | 56.0 | 0.5294 | 0.4988 | 0.2321 |
| 4.0 | 26.0 | 41.0 | 0.6154 | 0.5438 | 0.1463 |

五折均值 R@5@0.5 = 0.4760；与历史 CDG E3 的 0.4635 比较。

## 4. 候选 Oracle

| 指标 | 值 |
|---|---|
| n | 150 |
| full_cov0.5 | 0.88 |
| top5_cov0.5 | 0.7067 |
| top5_mean | 0.5556 |
| top10_cov0.5 | 0.82 |
| top10_mean | 0.5832 |
| top20_cov0.5 | 0.84 |
| top20_mean | 0.5872 |
| top40_cov0.5 | 0.8467 |
| top40_mean | 0.5883 |

## 5. Gate 0

数据完整、哈希与折一致、D8 可复现；进入候选对构建。