# Phase 0 — 数据审计与协议冻结（AuroraAlign-CDG）

> 新项目 `D:/success/AuroraAlign-CDG` 对 `AuroraAlign`、`AuroraAlign-MSP`、`AuroraAlign-CSDM` 与 Codex 审计目录**只读**。没有修改任何原始图像、人工框、文本库、Embedding 缓存或模型权重。

## 1. 来源核对

| 项目 | 实测 |
|---|---|
| 原始项目 | D:\success\AuroraAlign |
| MSP / CSDM（只读参考） | D:\success\AuroraAlign-MSP / D:\success\AuroraAlign-CSDM |
| Codex 审计 | D:\success\AuroraAlign\results\codex_native_vision_20261113 |
| 区域 / 文本 / 相容性记录 | 354 / 112 / 39648 |
| 354×112 = 39648 | 成立 |
| 候选窗口 / 图像 | 81352 / 354 |
| 每图候选数 min/median/max | 224 / 230.0 / 230 |
| 候选尺度 | {'small': 58342, 'medium': 17346, 'large': 5664} |

## 2. 完整性

| 检查项 | 结果 |
|---|---|
| regions | 354 |
| texts | 112 |
| compatibility_rows | 39648 |
| expected_rows | 39648 |
| row_count_matches | True |
| duplicate_region_ids | 0 |
| duplicate_text_ids | 0 |
| duplicate_image_sha256 | 0 |
| images_with_multiple_regions | 0 |
| n_unique_images | 354 |
| invalid_boxes | 0 |
| missing_original_images | 0 |
| image_sizes_observed | [[440, 440]] |

## 3. 划分与泄漏审计

| 检查项 | 值 |
|---|---|
| regions_unmapped_to_a_fold | 0 |
| images_crossing_folds | 0 |
| duplicate_sha_groups_across_folds | 0 |
| date_groups_across_folds | 0 |
| calendar_days_across_folds | 1 |
| n_date_groups | 206 |
| candidates_unmapped_to_a_fold | 0 |
| candidate_images_crossing_folds | 0 |
| n_candidate_images | 354 |
| inner_val_sizes | {0: 33, 1: 33, 2: 33, 3: 33, 4: 33} |

外层五折复用 `date_group` 分组，与 AuroraAlign / MSP / CSDM 使用同一批测试图像；候选窗口按 `image_id` 继承所在折（`candidate_images_crossing_folds = 0`）。

## 4. 弱标签与负样本定义

| 概念 | 本项目的处理 |
|---|---|
| 可靠图像级负例 | 204 张 generated_proposal 图像（图像级 label=0） |
| 候选级训练负例 | 正/负图像内实际采样的候选；**未标注候选不等于背景** |
| 未标注/可能含目标 | IoU<0.1 的候选在排序损失中按 ignore 处理 |
| Codex 形态描述 | weak label（unverified），仅用于诊断与弱一致性分析 |
| 专家真值 | 不存在；不计算 mAP/AP50 |

## 5. 文本对比对（冻结）

| 集合 | 对数 | 组 |
|---|---|---|
| T1 | 2 | curl, spiral |
| T2 | 11 | curl, spiral |
| T3_seed0 | 11 | random |
| T3_seed1 | 11 | random |
| T3_seed2 | 11 | random |

审计：目标—干扰文本最大余弦 = 0.8039，平均 = 0.6814，高相似度（>0.90）对数 = 0。`hook_fold` 文本**从不**作为负类；详细表见 `data/text_pairs/text_pair_audit.csv` 与 `reports/text_pair_analysis.md`。

## 6. 参考数字（只读引用，Phase 0b 复现对照）

| 参考方法 | R@5@0.5 | Mean IoU@5 | FPR |
|---|---|---|---|
| D0 | 0.3802 | 0.4720 | 0.5175 |
| D1 | 0.4697 | 0.5014 | 0.2752 |
| D8 | 0.4941 | 0.5149 | 0.2643 |

## 7. 交付

- `data/manifests/region_manifest.csv`、`text_manifest.csv`、`compatibility_standardized.csv`；
- `data/splits/fixed_cv.csv`（同时提供 `fixed_outer_cv.csv` 兼容旧代码）、`inner_folds.csv`；
- `data/pair_matrices/`（基线监督配对）、`data/text_pairs/`（T1/T2/T3 + 审计）；
- `data/proposal_metadata/candidate_inventory.csv`；
- `configs/locked_protocol.yaml`、`results/phase0/audit.json`。

## 8. Gate 0

数据关系完整、候选按图归折、无跨折泄漏、编码器与预处理一致、文本对规则先于结果固定、协议冻结 —— **Gate 0 通过**。