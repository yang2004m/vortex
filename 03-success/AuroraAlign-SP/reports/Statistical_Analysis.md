# Statistical Analysis

统计单位是**日期组（事件代理）**；不把同一图像的多 patch 当独立样本。

| 配置 | 对比 | ΔR@5@0.5 | CI 下界 | CI 上界 | 改善折数 | 变差折数 |
|---|---|---|---|---|---|---|
| B1_image_mean | B0_frozen → B1_image_mean | 0.2872 | 0.2067 | 0.3884 | 5 | 0 |
| B2_text_only | B0_frozen → B2_text_only | 0.2399 | 0.1602 | 0.3417 | 5 | 0 |
| B3_dual | B0_frozen → B3_dual | 0.2794 | 0.1789 | 0.3930 | 5 | 0 |
| B4_dual_pres | B0_frozen → B4_dual_pres | 0.2989 | 0.2322 | 0.3671 | 5 | 0 |
| B5_image_12texts | B0_frozen → B5_image_12texts | 0.2864 | 0.2065 | 0.4033 | 5 | 0 |
| B6_image_learnable | B0_frozen → B6_image_learnable | 0.2752 | 0.2034 | 0.3729 | 5 | 0 |

CI 为 4000 次折级 bootstrap（n=5 折，分辨率有限，仅作参考）。种子方差见 `results/phase1/runs.csv`。