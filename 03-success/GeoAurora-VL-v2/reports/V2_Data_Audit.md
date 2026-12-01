# V2 Data Audit（可用数据与监督能力核对）

本阶段只使用**现有**数据与**已缓存**的 Qwen3-VL-Embedding，不请求任何新的外部标注。

## 1. 图像与标注

- 正样本：150 张 440×440 ASI，各 1 个人工确认框；中位框 107×103 px。
- 负样本：204 张非涡旋整图（目录约定标签）。
- 正样本可解析观测日期：92 个日期组；负样本：113 个。
- `annotation_complete` 已知？False；`morphology_label` 已知？False。

## 2. 划分与事件独立性

沿用 v1 的事件级（日期组）60/20/20 划分：

| split | 正图 | 负图 | 正事件 | 负事件 | 正图已有窗口 embedding |
|---|---|---|---|---|---|
| train | 90 | 122 | 43 | 50 | 90 |
| val | 30 | 41 | 25 | 31 | 30 |
| test | 30 | 41 | 25 | 32 | 30 |

**独立事件数量**：测试集正类事件数见上表，是评价置信区间宽度的上限来源；同一图像衍生的多个 Patch 从不被当作独立事件。

## 3. 冻结 embedding 资产

| 资产 | 向量数 | 维 | 说明 |
|---|---|---|---|
| windows_small | 34582 | 2048 | v1 cache (150 positive + 60 negative images) |
| windows_medium | 10290 | 2048 | v1 cache (150 positive + 60 negative images) |
| windows_large | 3360 | 2048 | v1 cache (150 positive + 60 negative images) |
| neg_windows_small_v2 | 24420 | 2048 | newly encoded non-vortex windows (rejection test) |
| neg_windows_medium_v2 | 7252 | 2048 | newly encoded non-vortex windows (rejection test) |
| neg_windows_large_v2 | 2368 | 2048 | newly encoded non-vortex windows (rejection test) |
| pos_crop_f1.0 | 150 | 2048 | region crops (v1 cache) |
| pos_crop_f1.25 | 150 | 2048 | region crops (v1 cache) |
| pos_crop_f1.5 | 150 | 2048 | region crops (v1 cache) |
| pos_crop_f2.0 | 150 | 2048 | region crops (v1 cache) |
| neg_crop_random | 204 | 2048 | region crops (v1 cache) |
| pos_random_crop(IGNORE) | 150 | 2048 | region crops (v1 cache) |
| text_bank | 156 | 2048 | 156 texts (T0/T1/T2/T3/I0/ambiguous) |

## 4. 连续观测帧（可复用于后续时序工作，本阶段不使用）

- `data/Event`：433 帧 PNG（10 s 间隔，日期 20180324, 20180326, 20180328, 20180419, 20180421, 20180423, 20180425）。
- Yellow River Station 数据集：9201 帧 JPG（arc/drapery/hotspot/radial 四类，无涡旋框）。
- 这些帧**没有**涡旋框标注，且与本阶段 150 张带框图不是同一次观测，因此不用于训练或测试。

## 5. 监督能力的明确边界

| 用途 | 可用样本 | 说明 |
|---|---|---|
| 正区域 | 150 个框 × 4 档上下文 | 框为模型辅助人工确认，`annotation_complete` 未知 |
| 可靠负区域 | 204 个非涡旋整图的随机裁剪 | 图像级非涡旋标签可继承到其任意子区域 |
| IGNORE 区域 | 150 个涡旋图像随机裁剪 + 所有未标注窗口 | **不得**作为负样本 |
| 困难负样本 | 从 204 个可靠负区域中按语义相似度筛选 | 仍属可靠标签 |
| AP50 / mAP | 不可计算 | 标注不完整（v1 已建立的规则） |

## 6. 结论

1. 可以在**不新增标注**的前提下构建跨模态区域训练集：150 正区域（含上下文扩展）+ 204 可靠负区域；
2. 事件级划分与事件级交叉验证均可执行（日期组数量足够做 5 折）；
3. 连续帧存在但无涡旋标注，本阶段仅记录为后续时序研究的可用资源；
4. 实例级 AP 仍不可计算，所有报告只使用 Recall@K / Pointing / IoU / 图像级 FPR。