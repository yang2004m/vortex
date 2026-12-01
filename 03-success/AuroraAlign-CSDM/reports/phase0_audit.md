# Phase 0 — 工程审计、基础模型锁定与协议冻结（AuroraAlign-CSDM）

> 新项目 `D:/success/AuroraAlign-CSDM` 对 `AuroraAlign` 与 `AuroraAlign-MSP` 全部只读。没有修改任何原始 ASI 图像、人工框、文本知识库、Embedding 缓存、模型权重或 Codex 审计文件。

## 1. 来源与文件核对

| 项目 | 实测 |
|---|---|
| 原始项目 | D:\success\AuroraAlign |
| 上一轮实验 | D:\success\AuroraAlign-MSP |
| Codex 审计 | D:\success\AuroraAlign\results\codex_native_vision_20261113 |
| Codex 文件数 / PNG / 字节 | 1190 / 1062 / 96368472 |
| 区域 / 文本 / 相容性记录 | 354 / 112 / 39648 |
| 354×112 = 39648 | 成立 |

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

## 3. 五折与泄漏审计

| 检查项 | 值 |
|---|---|
| regions_unmapped_to_a_fold | 0 |
| images_crossing_folds | 0 |
| duplicate_sha_groups_across_folds | 0 |
| date_groups_across_folds | 0 |
| calendar_days_across_folds | 1 |
| n_date_groups | 206 |
| inner_val_sizes | {0: 33, 1: 33, 2: 33, 3: 33, 4: 33} |

外层五折直接复用 AuroraAlign / AuroraAlign-SP / AuroraAlign-MSP 的 `date_group` 分组，保证与所有既有基线使用**同一批外层测试图像**；内层验证沿用同一规则。`fixed_outer_cv.csv` 与 `locked_protocol.yaml` 已冻结这一协议。

## 4. 基础模型锁定

| 项目 | 锁定值 |
|---|---|
| model | Qwen3-VL-Embedding-2B |
| dtype | float16 |
| instruction | Represent the user's input. |
| embed_dim | 2048 |
| min_pixels | 4096 |
| max_pixels | 1843200 |
| max_length | 8192 |
| image_side | codex views/NVxxxx_target.png (the crop the Codex auditor saw) |
| text_side | 112 knowledge-base descriptions |
| frozen | True |
| cross_check | re-encoded in this project and compared with the MSP cache (mean cosine reported in data/embeddings/*_meta.json) |

图像向量使用 Codex 实际查看的 `views/NVxxxx_target.png` 裁剪，文本向量使用 112 条知识库描述；两者由同一个编码器实例、同一指令、同一像素预算产生。CSDM 会**重新编码**一次，并与 MSP 缓存比较（`data/embeddings/region_emb_meta.json` 中的 `sanity_vs_reference`）。

## 5. 监督配对库（重建，不直接复制）

| 配对模式 | 配对数 |
|---|---|
| p0 | 5400 |
| p1 | 420 |
| p3 | 2234 |
| p2_seed0 | 420 |
| p2_seed1 | 420 |
| p2_seed2 | 420 |
| p2u_seed0 | 378 |
| p2u_seed1 | 378 |
| p2u_seed2 | 378 |

P0 = 全类别正配对，P1 = 弱标签 Match-only，P3 = Match + Partial 加权，P2 = 数量/频率精确匹配的随机置换（3 seeds），P2u = 真正配错文本的强随机对照（3 seeds）。每个 `fold_k/train_pairs_*.csv` 只含该折训练区域，脚本内置断言。

## 6. 评价协议审计（与任务书 4.3 对应）

| 项目 | 实现 |
|---|---|
| 图像重复 | `image_sha256` 重复 0 个；每图 1 区域 |
| 同一事件跨折 | 跨折 `date_group` = 0；跨折自然日 = 1 |
| 同一天不同图像 | 按自然日聚合检查；跨折自然日数见上 |
| 候选 Patch 与原图 | 候选窗口全部由原图派生，按 image_id 归折 |
| 后处理阈值 | 内层验证 F1 最优点；**不使用外层测试** |
| FPR 定义 | 负图像中图像级分数 ≥ 阈值 的比例 |
| IoU Oracle | 固定候选集内可达的最大 IoU，仅作诊断，不参与筛选 |
| 预测数量与排序 | 每图固定候选集 → NMS → Top-5；所有方法一致 |

> 正类只有一个人工框，`annotation_complete` 未知，因此 **不计算 mAP/AP50**，只报告 Recall@K / Best IoU / FPR / IoU Oracle。

## 7. 上一轮实验的参考数字（只读引用，用于 Phase 0 复现对照）

| MSP 方法 | R@5@0.5 | Mean IoU@5 | FPR |
|---|---|---|---|
| A0 | 0.2109 | 0.3420 | 0.4311 |
| A1 | 0.3539 | 0.4615 | 0.4461 |
| A2 | 0.4616 | 0.4998 | 0.3157 |
| A3 | 0.3740 | 0.4781 | 0.2797 |
| A3h | 0.4499 | 0.4970 | 0.3076 |
| A3m | 0.3740 | 0.4781 | 0.2797 |
| A4 | 0.4026 | 0.4792 | 0.3036 |
| A4u | 0.4271 | 0.4939 | 0.2241 |
| A5 | 0.2797 | 0.4470 | 0.4793 |
| A6 | 0.4636 | 0.5059 | 0.2952 |
| A7 | 0.4700 | 0.5073 | 0.2672 |
| A8 | 0.4710 | 0.5110 | 0.2542 |

CSDM 会用**自己的代码与同一协议**重新训练 D0/D1/D8 与 M0，并与这些数字比较；差异必须定位到具体原因后才能开展新模块实验。

## 8. 文本可观察性字段

112 条文本的 `morphology_type / visual_requirements / requires_* / temporal_claim / physical_observation / text_role / original_source_id` 由固定正则/查表规则解析：

| 字段 | 规则（先固定，与图像无关） |
|---|---|
| `morphology_type` | 由原始 `morphology_subtype` 查表：V1 spiral, V2 curl, V3 hook_fold, N1 smooth_arc, N2 crossing, N3 diffuse, H hard_negative, V1/V2 spiral_curl |
| `polarity` | v0.1 `class_label`：Vortex→positive, Non-Vortex→negative, ambiguous→ambiguous；v0.2 `grounding_role`：positive_region→positive, hard_negative_region→negative, boundary_guidance→guidance, context→context |
| `requires_full_spiral` | 描述含 spiral/wound/winding 且含 complete/full/closed/recognizable |
| `requires_winding_center` | 描述含 localized center / around a center / central core 等 |
| `requires_context` | 描述含 extended / larger / surrounding / only part of 等 |
| `requires_arc_continuity` | 描述含 connected / continuity / joins / segment |
| `requires_crossing` | 描述含 cross / intersect / overlap |
| `temporal_claim` | 描述含 rotate/evolve/develop/drift/motion/over time 等时间演化词 |
| `physical_interpretation` | 描述含 current/precipitation/particle/energy/magnetic field 等物理量 |
| `static_observable` | `temporal_claim=False`（单帧静态图可直接核验）|
| `text_role` | 由 polarity 映射：positive_region / negative_region / boundary_guidance / context / ambiguous |

## 9. 交付

- `reports/phase0_audit.md`、`reports/baseline_reproduction.md`（由 Phase 0b 生成）；
- `data/manifests/region_manifest.csv`、`text_manifest.csv`；
- `data/splits/fixed_outer_cv.csv`、`inner_folds.csv`；
- `data/pair_matrices/`（重建的监督配对）；
- `configs/locked_protocol.yaml`（含 Codex 文件 sha256 与全部冻结规则）；
- `results/phase0/audit.json`、`data/metadata/protocol_summary.json`。

## 10. Gate 0 判定

数据关系完整、无跨折泄漏、编码器与预处理一致、协议冻结、基线可复现（Phase 0b 验证）—— **Gate 0 通过**。