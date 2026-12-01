# 视觉主投影器适配对照报告

本轮只在现有主视觉投影器的两个线性层增加rank8 LoRA；语言LoRA初始化与原63.53%对照完全相同。损失恢复均匀权重，图片顺序、输入、答案、提示、60步和学习率保持配对。视觉Transformer、deepstack投影和所有原始权重冻结。

|版本|TP|计分FP|FN|Precision|Recall|F1|
|---|---:|---:|---:|---:|---:|---:|
|uniform_sft60_reused|27|13|18|67.50%|60.00%|63.53%|
|vision_merger_sft60|27|12|18|69.23%|60.00%|64.29%|
|dedicated448_seed26|32|9|13|78.05%|71.11%|74.42%|

全部39图45框先池化TP/FP/FN，主规则strict IoU>0.5；补充IoU0.3/0.7不替代主规则。旧专用模型为seed26，74.42%，不混用三seed均值74.81%。

## 单目标与多目标

|版本|子集|TP|FP|FN|F1|
|---|---|---:|---:|---:|---:|
|uniform_sft60_reused|single|25|9|9|73.53%|
|uniform_sft60_reused|multiple|2|4|9|23.53%|
|vision_merger_sft60|single|25|9|9|73.53%|
|vision_merger_sft60|multiple|2|3|9|25.00%|
|dedicated448_seed26|single|25|8|9|74.63%|
|dedicated448_seed26|multiple|7|1|4|73.68%|

相对原SFT的F1变化：+0.76个百分点；TP/FP/FN变化分别为0/-1/0。正负结果均保留，不追加参数、阈值、提示或种子搜索。

## 数据、来源与限制

原3日期fold，seed26，每fold25–27训练图、60步，共180次更新和720次训练样本前向。每张图只由未训练其整日期组的模型预测；全部3final锁定后才统一39次生成。原始图像与框不改，原63.53%和旧448对照只读复用，不重训或重问。

历史39图已反复用于分析和设计，本轮仍是内部开发；日期分组不等于独立物理事件，不能当新盲测。没有新专家空间标注和真实负图部署验证，计分FP不等于专家确认自然误检。视觉编码器主体与原投影权重冻结，新增仅主投影器LoRA，语言q/v继续更新；不是新架构创新。

## 验收与文件

GPU预检只做3次人工图更新，预检模型不作初始化；微批梯度、磁盘恢复后下一步、训练/推理精度变化已核验。80个已知偏置只允许精确float16/float32转换，其余冻结状态及所有数值保持完整SHA不变。推理每fold末端在断言前保存原始与数值签名。

全部180步与原SFT的720图片输入/顺序逐项配对核对，权重统一为1；所有3final的148个LoRA张量CPU严格重载、有限值与SHA通过，39个新输出独立解码。此为同作者本地审计，不是独立P2或整个研究项目完成。

metrics.csv、target_count_metrics.csv、fold_metrics.csv、per_image_metrics.csv、missed_targets.csv、unmatched_predictions.csv与scored_predictions.json保留全部数值；raw_predictions.json保留原始文本。六个预登记病例只用于必要视觉QA，未按好坏挑选。