# Ablation Study

| 编号 | 方法 | R@5@0.3 | R@5@0.5 | Mean IoU | FPR | 文本有效秩 |
|---|---|---|---|---|---|---|
| E0 | Frozen Qwen | 0.498 | 0.132 | 0.303 | 0.553 | 15.30 |
| E1 | Image-only | 0.921 | 0.419 | 0.480 | 0.308 | 1.00 |
| E2 | Dual | 0.927 | 0.411 | 0.480 | 0.256 | 1.00 |
| E3 | Dual + pointwise | 0.944 | 0.431 | 0.483 | 0.303 | 1.01 |
| E4 | Dual + global relation | 0.912 | 0.405 | 0.475 | 0.239 | 1.00 |
| E5 | Dual + intra relation | 0.912 | 0.405 | 0.475 | 0.239 | 1.00 |
| E6 | Dual + neighbourhood | 0.912 | 0.405 | 0.475 | 0.239 | 1.00 |
| E7 | Dual + semantic ranking | 0.912 | 0.405 | 0.475 | 0.239 | 1.00 |
| E8 | Dual + combined | 0.912 | 0.405 | 0.475 | 0.239 | 1.00 |
| E9 | Learnable prototype | 0.918 | 0.407 | 0.478 | 0.273 | 22.87 |

注：E4–E8 取该变体在 λ 网格上的**最优选中行**（与 `selected.csv` 对应），不是全网格平均；E0–E3、E9 来自 Phase 1。