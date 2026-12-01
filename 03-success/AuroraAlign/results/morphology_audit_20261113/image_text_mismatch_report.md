# 图像—文本相容性审计

方法是**盲态视觉模型观测 + 显式文本条件规则**，不是模型逐一阅读112条文本后直接作出的多模态判断，也不是Qwen Embedding余弦相似度。每条文本的条件及每对判定理由均保存。

本阶段区域354个，文本112条（v0.1为80，v0.2为32条英文视觉描述），合计39648对。v0.1中含标签决策的句子保留为unknown。

match要求所有映射关键条件均有yes证据；partial为部分yes、余项未测或不清楚；mismatch要求至少一项明确反证；没有足够证据为unknown。重复形态分歧、低可见度或卷绕不确定时优先unknown。没有从正样本来源推导match，也没有从0目录推导mismatch。

## 经常出现反证的描述

下表是当前候选区域分布中的自动反证率，不等于文本科学错误率；一个准确的Spiral描述在大量Bend区域上mismatch是合理现象。不能据此自动删除文本。

|库|文本ID|match|partial|mismatch|unknown|反证率|
|---|---|---:|---:|---:|---:|---:|
|v0.1|T009|0|0|307|47|0.867|
|v0.1|T004|0|0|303|51|0.856|
|v0.1|T005|0|0|303|51|0.856|
|v0.1|T013|0|4|303|47|0.856|
|v0.2|G_P02_visual|0|0|303|51|0.856|
|v0.2|G_P05_visual|0|0|303|51|0.856|
|v0.2|G_B04_visual|0|13|293|48|0.828|
|v0.1|T001|0|13|292|49|0.825|
|v0.1|T002|0|59|248|47|0.701|
|v0.1|T015|21|38|248|47|0.701|
|v0.2|G_P03_visual|0|59|248|47|0.701|
|v0.2|G_P11_visual|21|38|248|47|0.701|
|v0.2|G_P12_visual|0|59|248|47|0.701|
|v0.1|T003|0|24|232|98|0.655|
|v0.1|T006|0|72|232|50|0.655|

对应完整英文文本与分母见text_compatibility_summary.csv；逐图证据见image_text_compatibility.csv。

## 观测能力不足

有些文本提到精细尺度、间隙、边缘锐度、暗背景、相对宽窄或复杂实例关系，本次观测schema没有直接测量，必须保留unknown/partial。最常见未测条件：[["smooth_arc", 19], ["elongated", 11], ["fuzzy_edges", 7], ["localized", 6], ["separate_paths", 6], ["boundary", 5], ["__nonvisual__", 4], ["inward_bend", 3], ["sharp_edges", 3], ["!narrow_band", 3], ["broad_patch", 3], ["separated_ends", 3], ["terminal", 2], ["simple_intervals", 2], ["narrow_band", 2]]。这反映审计器覆盖限制，不能冒充图像不满足条件的证据。

## 可用于何种配对

candidate_pairs_for_expert_review.json保存自动match审阅候选，同时保留原标注的质量红旗；所有expert_verified及eligible_for_supervised_training均为false。match仅表示已映射条件被模型观测支持，不代表没有其他图像问题。目前没有可以声称可靠的专家核验训练配对。候选应逐项检查原图、目标与上下文，确认文本中的每个几何限定都可见，然后由人工签署。

## 保持Unknown的区域

重复推理不一致、对比度低、卷绕不清、遮挡或缺乏上下文、文本关键条件未被测量的区域/文本组合不进入细粒度形态监督。review_priority.csv可填写专家修订；不得覆盖原模型输出。
