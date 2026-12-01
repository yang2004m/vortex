# 数据划分（事件级 60/20/20）

`data_split.csv` 列：image_id, label, batch, date_group, split。

分组键为观测日期（`date_group`）；4 张无时间戳正样本合并为 `undated_seq` 一组；
同一日期同时含正负样本时整组进入同一 split。

| split | 正 | 负 |
|---|---|---|
| train | 90 | 122 |
| val | 30 | 41 |
| test | 30 | 41 |

限制：original100 批次文件名已重命名（001–100.jpg），无时间戳，无法还原真实事件，
因此这是**日期级**近似划分，不是严格事件级独立测试。
