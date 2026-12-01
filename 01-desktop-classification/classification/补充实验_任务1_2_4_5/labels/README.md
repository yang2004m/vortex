# 场景分组标签：AI 视觉筛选

日期：2026-10-14。标签由 AI 实际查看联系表后给出，**不是专家标注，也没有新增或修改类别标签、定位框、训练/验证划分**。选样未使用任何模型输出。

## 文件与来源

- `scene_labels_loc39.csv`：现存 39 张定位图、45 个原始框的图像级场景标签。独立 `visual_recheck` 查看 `review/loc39_review_page01.jpg` 至 `page05.jpg`，`experiment_audit` 随后也查看全部五页并冻结其保守结论。
- `strong_arc_negatives.csv`：40 张强弧负类候选，路径全部指向当前 `data/Aurora-tscam调整后/val/0`。负类身份来自保留的现有 class0 标签，不是 AI 新认定“物理上没有涡旋”。
- `difficulty_manifest_ai.csv`：对接评测接口的 79 行清单：39 行 `localization` + 40 行 `classification`。`id` 为真实绝对路径 SHA256 的前 16 位；`reviewed=1` 指 AI 已进行视觉复核，`reviewer` 和 `review_type` 明确标注 AI 来源。`true/false/uncertain` 分别映射为 `1/0/空白`，不把不确定项当作否定标签。
- `../review/val0_scene_screening.csv`：120 张旧 Aurora val/0 联系表的完整筛选审计。前 60 张由 `experiment_audit` 查看 `val0_screen_page01.jpg` 至 `page05.jpg`；后 60 张由独立 `visual_recheck` 查看 `page06.jpg` 至 `page10.jpg`。全部 120 张逐文件核验其在调整后 val/0 或 val/1 的存在状态。
- `../review/scene_label_summary.json`：计数、排除项及口径。
- `../review/build_scene_labels.py`：固定逐图复核意见及清单生成逻辑；仅写本目录和 review，不执行模型、训练、数据增强或重划分。

## 保守判据与计数

`weak_vortex=true`：原始 GT 框内的局部卷曲/纹理信号低对比、模糊或难辨；不能只因全图暗而给真。多框图的目标强弱混合、细节判断有限时标 `uncertain`。这是图像级分组，不能当作逐框弱信号标注。

定位图的 `strong_arc_background=true`：GT 框外可见明显明亮、延伸的极光弧，与局部目标产生视觉竞争；细直卫星线不计。负类候选的 `strong_arc_background=true`：可辨的明亮、连贯、主导长弧；仅全图亮、点状眩光或噪点不足以入选。不确定项不进入强弧负类评价组。

39 张定位图：weak 为 **true 16 / false 14 / uncertain 9**；strong arc background 为 **true 28 / false 7 / uncertain 4**。两类分组可以重叠，不是互斥困难等级。

120 张负类初筛图中，9 张在当前调整后验证集已为 class1，均排除：索引 **1、4、7、10、16、18、43、61、111**。其余经保守视觉判据得到 66 张仍为 class0 的强弧候选。为冻结 30–50 张的可复核小组，按文件名年份每年最多 6 张、按联系表索引顺序取前面的合格图；2003 年只有 4 张，其余 2004–2009 年各 6 张，共 **40 张、40 个不同基础文件名**。其余 26 张合格图仍在完整审计 CSV 中，不根据模型表现补入。

## 评价边界

这些分组支持探索性场景比较，不能写成专家核验的弱涡旋/强弧测试集、独立事件集、跨站集或论文原始 150 张定位集。沿用当前验证集，其时间相邻帧/同源前缀的训练重合风险没有解除。

对 40 张 class0 图，建议报告相对于现有类别标签的误报率、负类正确率及逐图预测。这个全负组没有正例，单独的正类 recall/F1 不提供完整检测性能。当前没有对这 40 张新增空 GT 定位标注，不得直接用其计算经过专家核验的框级定位 FP 或“无涡旋真实性”。

在报告和结果表中保留 `AI_visual_screening_not_expert_annotation` 来源。`false` 表示未满足所用保守视觉判据，`uncertain` 表示判读不足；二者均不保证目标的真实物理强弱。
