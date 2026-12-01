# 跨模态对齐分析

所有指标都只反映**与 Codex 弱标签的一致性**，不是专家验证的 grounding accuracy。

## 1. 图文相似度 Margin（测试区域，M 与 X 的差）

| 方法 | mean(M) − mean(X) |
|---|---|
| D0 | 0.0804 |
| D2 | 0.0566 |
| D3 | 0.1482 |
| D4 | 0.0463 |
| D5 | 0.0931 |
| D6 | 0.2193 |
| D8 | 0.0298 |

## 2. 文本条件响应

| 方法 | Top-5 Jaccard | Top-1 位移(px) | 改写 Spearman | 弱标签平均名次 |
|---|---|---|---|---|
| D0 | 0.2460 | 117.4 | 0.6978 | 2.8935 |
| D2 | 0.1790 | 218.6 | 0.6569 | 3.4954 |
| D3 | 0.1100 | 226.5 | 0.6504 | 3.1991 |
| D4 | 0.1630 | 222.8 | 0.6027 | 3.5764 |
| D5 | 0.3370 | 93.0 | 0.7291 | 3.0093 |
| D6 | 0.4130 | 79.0 | 0.7894 | 3.2269 |
| D7 | 0.2410 | 114.9 | 0.6798 | 3.0116 |
| D8 | 0.2560 | 110.7 | 0.6775 | 2.9236 |

## 3. 结论

- 文本条件敏感度（Jaccard、Top-1 位移）只说明“换文本会换区域”，不代表语义正确；
- 语义正确性只能通过与弱标签的一致性间接衡量，且标签本身未经验证；
- 真实定位精度见 `reports/localization_results.md`，三者必须分开解读。

## 4. 产物

- `results/phase6/text_conditioned_predictions.csv`、`probe_overlap.csv`、`rephrase_stability.csv`、`weak_consistency.csv`；
- `results/phase7/semantic_margin.csv`、`text_conditioned_contrasts.csv`。