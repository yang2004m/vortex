# Phase 0 — 数据与工程审计（AuroraAlign-HVRG）

本项目对 AuroraAlign / MSP / CSDM / CDG 与 Codex 审计目录只读；新项目只复制 manifest、split、小规模 embedding 缓存，候选窗口缓存只读引用。

## 1. 数据清单

| 项目 | 实测 |
|---|---|
| 区域 | 354 |
| 文本 | 112 |
| 正类（人工框） | 150 |
| 图像级负类 | 204 |
| 唯一图像 | 354 |
| 原始图像存在 | 354/354 |
| 候选窗口 | 81352 |
| 候选图像 | 354 |
| 每图候选 min/median/max | 224 / 230.0 / 230 |

## 2. 文件身份与重复

| 检查 | 值 |
|---|---|
| image_sha256 重复组 | 0 |
| 重复 sha 行数 | 0 |
| 跨折重复 sha | 0 |
| 同一 image_id 跨折 | 0 |
| 跨折自然日 | 1 |

同一 sha 的多个文件副本如存在，均绑定同一 image_id / fold；跨折 sha 为 0，跨折 image_id 为 0。自然日跨折数为 1，与旧项目一致：**跨折分组采用 date_group（事件）而不是自然日**；若同一自然日被拆到不同折，是因为该日包含不同观测事件，具体样本见 `results/phase0/audit.json` 与 `data/splits/fixed_splits.csv`。

## 3. 五折

| fold_label | 数量 |
|---|---|
| 0_0 | 30 |
| 0_1 | 38 |
| 1_0 | 35 |
| 1_1 | 38 |
| 2_0 | 42 |
| 2_1 | 31 |
| 3_0 | 56 |
| 3_1 | 17 |
| 4_0 | 41 |
| 4_1 | 26 |

## 4. Embedding 缓存

| 项目 | 值 |
|---|---|
| region cache | 354 x 2048 |
| text cache | 112 x 2048 |
| dim | 2048 |
| region norm | 1.0 |
| text norm | 1.0 |

## 5. Gate 0

正负类齐全、候选按图归折、无跨折 sha/image 泄漏、embedding 维度一致；模型环境审计见 `reports/model_environment_audit.md`。**Gate 0 通过（见环境报告的资源限制）。**