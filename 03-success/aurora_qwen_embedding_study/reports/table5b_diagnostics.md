# Table 5b — Diagnostics: text-bank separability and the within-image crop control

## 1. Text–text cosine similarity inside each bank

`cross_sim` is the mean similarity between positive and negative descriptions of the same bank. If it is close to the within-class similarity, the contrastive score subtracts a signal that is indistinguishable from the signal it keeps.

| strategy | n_pos | n_neg | within-pos | within-neg | cross (pos↔neg) | margin |
|---|---|---|---|---|---|---|
| T0 | 6 | 6 | 0.8972 | 0.8675 | 0.8152 | 0.0523 |
| T1_balanced | 24 | 24 | 0.7454 | 0.6526 | 0.6552 | -0.0025 |
| T2_balanced | 12 | 12 | 0.7497 | 0.7064 | 0.6877 | 0.0187 |
| T3 | 12 | 8 | 0.7498 | 0.804 | 0.755 | -0.0052 |
| T3_balanced | 8 | 8 | 0.7338 | 0.804 | 0.7466 | -0.0129 |
| I0 | 12 | 8 | 0.7679 | 0.7865 | 0.754 | 0.0138 |

## 2. E2 control — GT crop vs a random crop of the *same* vortex image

A positive Δ means the model scores the human-box location higher than a random location of the same size in the same image, i.e. the effect is not merely global image statistics. Bootstrap CI resamples observation dates.

| strategy | n | mean D(GT crop) | mean D(random crop) | mean Δ | CI95 low | CI95 high | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| T0 | 150 | 0.0163 | -0.0364 | 0.0526 | 0.0461 | 0.0597 | 0.0 |
| T1_balanced | 150 | 0.0255 | -0.0467 | 0.0721 | 0.0631 | 0.0807 | 0.0 |
| T2 | 150 | 0.452 | 0.4083 | 0.0438 | 0.0318 | 0.0526 | 0.0 |
| T3 | 150 | 0.0009 | -0.0154 | 0.0163 | 0.0088 | 0.0192 | 0.0 |
| T3_balanced | 150 | -0.0022 | -0.0156 | 0.0133 | 0.0062 | 0.0166 | 0.0 |
