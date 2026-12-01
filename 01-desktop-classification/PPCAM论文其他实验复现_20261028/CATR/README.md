# CATR维度修正适配复现

基于作者CATR_cub固定commit，保留DeiT-small的224RGB／patch16／384维／12层6头、CSM、OCM、0.25分位稀疏规则、block0..block8九层学习图、四项AutomaticWeightedLoss；不退化成单CE。

作者原源不修改。独立运行副本只作包相对导入、删除未用ipdb、去掉loss构造的硬编码cuda放置，以及**MSE目标增加单通道维**。原[B,1,14,14]预测与[B,14,14]目标会跨样本广播为[B,B,14,14]，修为同图[B,1,14,14]，不增加detach、不改目标数值／loss系数。原始行为与修正fixture、最小diff保留；这是明示修复后的适配，不冒称逐字未改的官方运行结果。

固定同5475训练／603验证及PPCAM68400批次身份，不改图／标签。seed26新初态、无ImageNet预训练、100轮／batch8／AdamW1e-4／WD.05／cosine；两个分类CE都使用既定类权重。与作者原数据／预训练和PPCAM440灰度均有差异，不能当作完全公平的单模块因果实验或原Table I数值重现。

每轮主分类CE和完整CATR目标分开保存，原始分类logits、CATR与OCM原始图及原坐标保留；无定位F1／自动框正确性。8h／4GiB／剩余20GiB／最多256AMP跳步，不自动恢复。TSCAM完成技术交付并持久退出后才允许本组GPU预检；当前仅CPU准备。
