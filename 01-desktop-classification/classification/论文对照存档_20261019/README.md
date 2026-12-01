# 论文对照存档：相同预测在不同IoU下的表现

本存档保留当前几何回放实验、旧G1对照及最新定位瓶颈诊断；不修改任何原结果。

- 同一批234条OOF图像记录：两臂×3微调seed×39图，45个既有框/seed/arm。
- 固定score>=0.30、NMS0.30，分别按严格IoU>0.10/0.20/0.30/0.40/0.50/0.60/0.70/0.75/0.80/0.90重算，一对一匹配。
- 保存每个预测的原坐标、宽高比例、面积比例、中心偏移、每IoU的匹配结果；IoU受位置和尺度共同影响，不能当作纯框大小指标。
- 保存原39图的字节副本、既有GT、逐图预测JSON、源CSV、报告、图PNG/PDF/SVG和真实彩色/灰度观察记录。
- 正式主结果仍是IoU>0.50的58.89%；较宽松IoU>0.30为66.15%。改变评分标准不能写成模型改进。

`paper_tables/mean_iou_metrics.csv`用于论文IoU敏感性图；`prediction_geometry.csv`用于框大小/中心偏差分析；`per_prediction_iou_matches.csv`用于查某个框在不同标准下为何计对/计错。

使用 `D:/CodexEnvs/classification/python.exe -B code/recompute_iou_tables.py` 可仅凭本存档重算上述表，不需要GPU、checkpoint或原始目录。该命令只校验，不覆盖表。

ZIP是定位结果与图件的独立复查包，不是完整训练数据/权重备份。9个final权重已核验SHA并继续保留原只读路径，索引在 `snapshot/model_weight_index.json`；完整合成训练缓存和其他原始训练数据继续保留原项目路径。

本次39图为历史、已反复查看的日期组内部探索，原框非新增专家确认，只有阳性图；三seed共享同一预训练来源。不能当独立物理事件/外部盲测，也不能证明普通极光场景误报已受控。此次补充为同作者复核，未新增独立P2。

`candidate_center_diagnostics.csv`的原始top10中心覆盖仅是低分候选的乐观诊断，包含大量干扰；不是模型已达到的召回率。
