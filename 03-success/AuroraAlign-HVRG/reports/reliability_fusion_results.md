# 可靠性门控

门控只在训练折内层候选上训练；特征不包含测试框或测试类别标签。

## 1. 特征与标签

候选描述数 = 750；特征 = agree_LC, agree_CH, uncertain_count, conflict, pos_neg_margin, contrast_num, edge_trunc, desc_words；标签 = 使用 H 描述后目标候选排名是否改善（训练折）。

## 2. 门控诊断

| Gate | 平均开门率 | AUC vs 改善标签 |
|---|---|---|
| none | 1.0000 | 0.5000 |
| rule | 0.7468 | 0.5322 |
| learned | 0.5186 | 0.6773 |
| random | 0.5009 | 0.4904 |
| visual | 0.7923 | 0.5717 |

## 2b. 测试折融合（内层选 λ）

| Gate | R@5@0.5（测试折） |
|---|---|
| none | 0.4760 |
| rule | 0.4760 |
| learned | 0.4760 |
| random | 0.4760 |
| visual | 0.4760 |

## 3. 结论

- 若 learned/rule 的 AUC 接近 0.5，或门控不优于 none，则可靠性建模没有可验证的纠错价值；
- 本项目不把 4B 自报的 confidence 当作真实概率，也不使用测试框构造特征。

## 4. 产物

`results/phase7/gate_features.csv`、`gate_diagnostics.csv`、`summary.json`。