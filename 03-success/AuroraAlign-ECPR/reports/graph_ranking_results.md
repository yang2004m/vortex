# 稀疏图排序（开发 Probe）

只在 60 张开发图像的 Top-10 候选上运行；正图用人工框 IoU 评估。Gate 1 未通过，因此**没有**扩展到 354 图全量。

| 方法 | mu | lam | 权重 | n | R@5@0.5 | Mean IoU |
|---|---|---|---|---|---|---|
| win_count | nan | nan | standard | 30 | 0.5000 | 0.5282 |
| BT+D8 | 0.1 | 0.5 | standard | 30 | 0.4667 | 0.5156 |
| D8 | nan | nan | none | 30 | 0.4667 | 0.5355 |
| BT | 10.0 | nan | standard | 30 | 0.4333 | 0.5208 |

D8 在相同 Top-10 池内 R@5@0.5 = 0.4667；若 BT 不优于 D8，则图排序没有提供额外定位能力。

## 产物

`results/phase5/graph_ranking_results.csv`。