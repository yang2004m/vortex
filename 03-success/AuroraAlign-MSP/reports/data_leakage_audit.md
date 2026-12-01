# 数据泄漏审计（Phase 0）

## 1. 折协议

外层 5 折直接复用 AuroraAlign / AuroraAlign-SP 的 `outer_folds.csv`（按 `date_group` 分组），保证与既有基线使用**同一批外层测试图像**。内层验证来自 `inner_validation_splits.csv`（每个外层训练集内部再留出一组事件）。

## 2. 实测

| 检查项 | 值 |
|---|---|
| regions_unmapped_to_a_fold | 0 |
| images_crossing_folds | 0 |
| duplicate_sha_groups_across_folds | 0 |
| date_groups_across_folds | 0 |
| n_date_groups | 206 |
| calendar_days_with_timestamp | 113 |
| calendar_days_across_folds | 1 |
| n_images_without_id_timestamp | 150 |
| n_images_in_undated_group | 4 |
| undated_group_images | ['original100_target_T0001', 'original100_target_T0002', 'original100_target_T0003', 'original100_target_T0004'] |
| n_singleton_date_groups | 126 |
| fold_sizes | {'0_0': 30, '0_1': 38, '1_0': 35, '1_1': 38, '2_0': 42, '2_1': 31, '3_0': 56, '3_1': 17, '4_0': 41, '4_1': 26} |
| inner_val_sizes | {0: 33, 1: 33, 2: 33, 3: 33, 4: 33} |
| n_images_positive | 150 |
| n_images_negative | 204 |

## 3. 图像级 / 事件级检查

- **同一图像多裁剪**：候选窗口全部由原图派生，按 `image_id` 归折，不存在跨折；
- **哈希重复**：`image_sha256` 在 354 个区域上无重复，且无一组哈希跨折；
- **相邻帧**：负样本与部分正样本的图像名内嵌 UTC 时间戳（`c_NYYYYMMDDGhhmmss`），按自然日聚合得到 113 天，跨折自然日数 = 1；同一自然日/同一 `date_group` 的相邻帧不会分到不同折。
- **无时间戳 ID 的图像**：150 张（`original100` 100 张 + `new50` 50 张），其 `date_group` 沿用原划分（按拍摄日期）；其中只有 4 张落在 `undated_seq` 组。
- **事件组规模**：共 206 个 `date_group`，其中 126 个只含 1 张图像。

> date_group is the event proxy: 206 groups (72 for the 100-frame original100 batch, 36 for the 50-frame new50 batch, 113 dated days for the 204 negatives); no group, hash or calendar day crosses folds. 4 images have no date and use the 'undated_seq' group.

## 4. 全量审计带来的风险（任务 3.6）

Codex 已经对 **全部 354 张图像** 做过相容性判断，因此：

1. 不能把测试折的相容性判断用于选择训练文本；
2. 不能用**全量**审计得到的频率统计决定最终文本类别筛选；
3. 任何按相容性筛选文本的规则必须在**每个训练折内部**重新计算；
4. 本文件即对“此前的全量探索性审计”的完整披露。

本项目的处置：
- 正/负/上下文文本池由**文本库自身元数据**（`class_label` / `grounding_role`）固定，与任何图像无关；
- P1/P3 的配对只使用**训练折内**区域的相容性记录（见 `data/pair_matrices/fold_*/`，已按 `fold != f` 过滤），测试折区域从不进入训练配对；
- 可靠性分层规则在训练折内固定，不使用外层测试指标调阈值。

## 5. 结论

- 区域→折映射缺失：0；
- 跨折哈希组：0；跨折日期组：0；跨折自然日：1。
- **未发现跨折泄漏**；`undated_sequence` 的组内相关性已明确记录为局限。