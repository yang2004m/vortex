# Table 5 — Ablation Study (unified test set)

All rows use the identical 105-image vortex test set for localisation metrics and the identical 245-image test set for the whole-image/crop metrics.

| ID | Text scheme | Image input | Metric | Value | Note |
|---|---|---|---|---|---|
| A0 | Minimal Prompt | Full Image | E1 balanced_acc | 0.6083 | whole-image baseline |
| A1 | v0.1 | Full Image | E1 balanced_acc | 0.6571 | old KB |
| A2 | v0.2 contrastive | Full Image | E1 balanced_acc | 0.5095 | new KB |
| A2b | v0.2 positive-only | Full Image | E1 balanced_acc | 0.544 | positive-only text bank |
| B0 | Minimal Prompt | Target Crop | E2 balanced_acc | 0.8107 | GT crop f=1.0 |
| B1 | v0.2 contrastive | Target Crop | E2 balanced_acc | 0.6536 | GT crop f=1.0 |
| C0 | Minimal Prompt | Multi-scale Patch | E3 Recall@5 IoU0.3 | 0.6857 | zero-shot localisation baseline |
| C1 | v0.1 | Multi-scale Patch | E3 Recall@5 IoU0.3 | 0.6 | old KB |
| C2 | v0.2 Positive-only | Multi-scale Patch | E3 Recall@5 IoU0.3 | 0.4381 | positive morphology only |
| C3 | v0.2 Contrastive | Multi-scale Patch | E3 Recall@5 IoU0.3 | 0.1429 | positive + hard negatives |
| C4 | v0.2 Prototype | Multi-scale Patch | E3 Recall@5 IoU0.3 | 0.4667 | class prototype |
| C5 | Minimal Prompt | Patch (medium only) | E3 Recall@5 IoU0.3 | 0.7714 | best Recall@5 configuration |
| C6 | v0.1 | Patch (medium only) | E3 Recall@5 IoU0.3 | 0.7429 | best Recall@1 / pointing configuration |
| D1 | T1_balanced Contrastive | Patch + Context | E3 Recall@5 IoU0.3 | 0.619 | D0_fusion_a0.0 |
| D1 | T1_balanced Contrastive | Patch + Context | E3 Recall@5 IoU0.3 | 0.6857 | D0_fusion_a0.25 |
| D1 | T1_balanced Contrastive | Patch + Context | E3 Recall@5 IoU0.3 | 0.6476 | D0_fusion_a0.5 |
| D1 | T1_balanced Contrastive | Patch + Context | E3 Recall@5 IoU0.3 | 0.619 | D0_fusion_a0.75 |
| D1 | T1_balanced Contrastive | Patch + Context | E3 Recall@5 IoU0.3 | 0.6 | D0_fusion_a1.0 |
| D0 | T3_balanced Contrastive | Patch + Context | E3 Recall@5 IoU0.3 | 0.3619 | D0_fusion_a0.0 |
| D0 | T3_balanced Contrastive | Patch + Context | E3 Recall@5 IoU0.3 | 0.4 | D0_fusion_a0.25 |
| D0 | T3_balanced Contrastive | Patch + Context | E3 Recall@5 IoU0.3 | 0.3619 | D0_fusion_a0.5 |
| D0 | T3_balanced Contrastive | Patch + Context | E3 Recall@5 IoU0.3 | 0.2381 | D0_fusion_a0.75 |
| D0 | T3_balanced Contrastive | Patch + Context | E3 Recall@5 IoU0.3 | 0.1429 | D0_fusion_a1.0 |
| C3-small | v0.2 Contrastive | Patch (small only) | E3 Recall@5 IoU0.3 | 0.0286 | single-scale vs multi-scale |
| C3-medium | v0.2 Contrastive | Patch (medium only) | E3 Recall@5 IoU0.3 | 0.4095 | single-scale vs multi-scale |
| C3-large | v0.2 Contrastive | Patch (large only) | E3 Recall@5 IoU0.3 | 0.4476 | single-scale vs multi-scale |
| C3-topk | v0.2 Contrastive | Multi-scale Patch | E3 Recall@5 IoU0.3 | 0.3905 | top-K aggregation |

Paired comparisons on identical images (Δ = B − A, paired bootstrap 95% CI; McNemar on Recall@0.3):

| config_a | config_b | n_images | mean_iou_a | mean_iou_b | delta_iou | delta_ci95_low | delta_ci95_high | mcnemar_p |
|---|---|---|---|---|---|---|---|---|
| C0_minimal_prompt | C1_v01 | 105 | 0.3671 | 0.3307 | -0.0365 | -0.0737 | -0.0003 | 0.09314 |
| C0_minimal_prompt | C2_v02_positive | 105 | 0.3671 | 0.2861 | -0.081 | -0.1193 | -0.0422 | 0.000222 |
| C0_minimal_prompt | C3_v02_contrastive | 105 | 0.3671 | 0.1092 | -0.2579 | -0.2988 | -0.2169 | 0.0 |
| C0_minimal_prompt | C4_v02_prototype | 105 | 0.3671 | 0.3193 | -0.0478 | -0.0967 | -0.001 | 0.004444 |
| C0_minimal_prompt | C5_best_recall_T0_medium | 105 | 0.3671 | 0.4485 | 0.0814 | 0.0387 | 0.1251 | 0.149613 |
| C0_minimal_prompt | C6_best_pointing_T1_proto_medium | 105 | 0.3671 | 0.4216 | 0.0545 | 0.0088 | 0.1017 | 0.361595 |
| C0_minimal_prompt | small_only | 105 | 0.3671 | 0.0368 | -0.3304 | -0.3648 | -0.2973 | 0.0 |
| C0_minimal_prompt | medium_only | 105 | 0.3671 | 0.2643 | -0.1028 | -0.1549 | -0.0525 | 0.000264 |
| C0_minimal_prompt | large_only | 105 | 0.3671 | 0.2793 | -0.0878 | -0.126 | -0.0486 | 0.000802 |
| C1_v01 | C2_v02_positive | 105 | 0.3307 | 0.2861 | -0.0445 | -0.0899 | 0.0005 | 0.005988 |
| C1_v01 | C3_v02_contrastive | 105 | 0.3307 | 0.1092 | -0.2215 | -0.2624 | -0.1814 | 0.0 |
| C1_v01 | C4_v02_prototype | 105 | 0.3307 | 0.3193 | -0.0114 | -0.0577 | 0.0383 | 0.070394 |
| C1_v01 | C5_best_recall_T0_medium | 105 | 0.3307 | 0.4485 | 0.1178 | 0.0731 | 0.1672 | 0.002935 |
| C1_v01 | C6_best_pointing_T1_proto_medium | 105 | 0.3307 | 0.4216 | 0.091 | 0.0546 | 0.1296 | 0.002599 |
| C1_v01 | small_only | 105 | 0.3307 | 0.0368 | -0.2939 | -0.3307 | -0.2574 | 0.0 |
| C1_v01 | medium_only | 105 | 0.3307 | 0.2643 | -0.0664 | -0.1205 | -0.0163 | 0.009073 |
| C1_v01 | large_only | 105 | 0.3307 | 0.2793 | -0.0514 | -0.0852 | -0.016 | 0.01952 |
| C2_v02_positive | C3_v02_contrastive | 105 | 0.2861 | 0.1092 | -0.1769 | -0.2179 | -0.1351 | 3e-06 |
| C2_v02_positive | C4_v02_prototype | 105 | 0.2861 | 0.3193 | 0.0332 | -0.0095 | 0.0753 | 0.765992 |
| C2_v02_positive | C5_best_recall_T0_medium | 105 | 0.2861 | 0.4485 | 0.1624 | 0.1205 | 0.2012 | 0.0 |
| C2_v02_positive | C6_best_pointing_T1_proto_medium | 105 | 0.2861 | 0.4216 | 0.1355 | 0.0864 | 0.1802 | 2e-06 |
| C2_v02_positive | small_only | 105 | 0.2861 | 0.0368 | -0.2494 | -0.2845 | -0.2138 | 0.0 |
| C2_v02_positive | medium_only | 105 | 0.2861 | 0.2643 | -0.0218 | -0.0675 | 0.0266 | 0.779768 |
| C2_v02_positive | large_only | 105 | 0.2861 | 0.2793 | -0.0068 | -0.0402 | 0.0263 | 1.0 |
| C3_v02_contrastive | C4_v02_prototype | 105 | 0.1092 | 0.3193 | 0.2101 | 0.1663 | 0.2514 | 1e-06 |
| C3_v02_contrastive | C5_best_recall_T0_medium | 105 | 0.1092 | 0.4485 | 0.3393 | 0.2922 | 0.3824 | 0.0 |
| C3_v02_contrastive | C6_best_pointing_T1_proto_medium | 105 | 0.1092 | 0.4216 | 0.3124 | 0.2716 | 0.3552 | 0.0 |
| C3_v02_contrastive | small_only | 105 | 0.1092 | 0.0368 | -0.0724 | -0.0953 | -0.0511 | 0.000488 |
| C3_v02_contrastive | medium_only | 105 | 0.1092 | 0.2643 | 0.1551 | 0.116 | 0.1954 | 2e-06 |
| C3_v02_contrastive | large_only | 105 | 0.1092 | 0.2793 | 0.1701 | 0.1423 | 0.1971 | 0.0 |
| C4_v02_prototype | C5_best_recall_T0_medium | 105 | 0.3193 | 0.4485 | 0.1292 | 0.0845 | 0.1734 | 6e-06 |
| C4_v02_prototype | C6_best_pointing_T1_proto_medium | 105 | 0.3193 | 0.4216 | 0.1023 | 0.0534 | 0.1505 | 3.8e-05 |
| C4_v02_prototype | small_only | 105 | 0.3193 | 0.0368 | -0.2825 | -0.3179 | -0.2473 | 0.0 |
| C4_v02_prototype | medium_only | 105 | 0.3193 | 0.2643 | -0.055 | -0.1003 | -0.0099 | 0.429591 |
| C4_v02_prototype | large_only | 105 | 0.3193 | 0.2793 | -0.04 | -0.0772 | -0.0038 | 0.880396 |
| C5_best_recall_T0_medium | C6_best_pointing_T1_proto_medium | 105 | 0.4485 | 0.4216 | -0.0269 | -0.0735 | 0.0178 | 0.711071 |
| C5_best_recall_T0_medium | small_only | 105 | 0.4485 | 0.0368 | -0.4117 | -0.4568 | -0.368 | 0.0 |
| C5_best_recall_T0_medium | medium_only | 105 | 0.4485 | 0.2643 | -0.1842 | -0.2418 | -0.1283 | 2e-06 |
| C5_best_recall_T0_medium | large_only | 105 | 0.4485 | 0.2793 | -0.1692 | -0.2095 | -0.1291 | 3e-06 |
| C6_best_pointing_T1_proto_medium | small_only | 105 | 0.4216 | 0.0368 | -0.3849 | -0.4249 | -0.3478 | 0.0 |
| C6_best_pointing_T1_proto_medium | medium_only | 105 | 0.4216 | 0.2643 | -0.1573 | -0.2056 | -0.1079 | 1e-06 |
| C6_best_pointing_T1_proto_medium | large_only | 105 | 0.4216 | 0.2793 | -0.1423 | -0.1788 | -0.1036 | 1e-06 |
| small_only | medium_only | 105 | 0.0368 | 0.2643 | 0.2276 | 0.1912 | 0.2636 | 0.0 |
| small_only | large_only | 105 | 0.0368 | 0.2793 | 0.2425 | 0.2204 | 0.2652 | 0.0 |
| medium_only | large_only | 105 | 0.2643 | 0.2793 | 0.015 | -0.0219 | 0.0523 | 0.665466 |
