# 重排序错误修复分析

逐图比较 H0（D8）与各描述条件的 Best IoU；`recovered` = H0 未命中但方法命中，`degraded` = H0 命中但方法未命中。

| Setting | 方法 | 修复 | 退化 |
|---|---|---|---|
| A | H2 | 19 | 28 |
| A | H3 | 15 | 38 |
| A | H4 | 18 | 31 |
| B | H7 | 0 | 0 |
| B | H8 | 0 | 0 |
| B | H9 | 0 | 0 |

## 说明

- Setting A 只在已描述的 Top-5 池内重排，负类无描述（FPR 不适用）；
- Setting B 在全部候选上重排，未描述候选保留 D8；
- 由于内层选参 λ=0，H5–H11 的选定结果与 H0 相同；固定 λ=0.5 诊断见 `reports/frozen_reranking_results.md`。

## 产物

`results/phase6/error_recovery_per_image.csv`、`error_recovery_summary.csv`。