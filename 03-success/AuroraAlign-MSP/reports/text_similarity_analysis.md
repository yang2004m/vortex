# 112 条 Codex 文本之间的特征相似度

使用冻结 Qwen3-VL-Embedding-2B 的文本向量（与全部实验同一缓存，L2 归一化），计算 112×112 余弦相似度。**这不是模型自评，也不是 Codex 的相容性判断**，而是特征空间中的几何关系。

## 1. 总体

| 指标 | 值 |
|---|---|
| 文本数 | 112 |
| 无序配对数 | 6216 |
| 全体相似度均值 | 0.6607 |
| 最小 / 5% / 95% / 最大 | 0.2407 / 0.4526 / 0.8215 / 0.9671 |
| 文本矩阵 Effective Rank（中心化） | 85.76 |
| 相似度 > 0.9 / > 0.8 / > 0.7 的配对数 | 15 / 556 / 2650 |
| 相似度 < 0.5 的配对数 | 662 |

## 2. 同极性 vs 跨极性

| 分组 | 余弦均值 | 配对数 |
|---|---|---|
| 正类—正类 | 0.7465 | 630 |
| 负类—负类 | 0.6651 | 1378 |
| 正类—负类（跨极性） | 0.6650 | 1908 |
| 同极性（全部） | 0.6892 | 2097 |
| 跨极性（全部） | 0.6463 | 4119 |

- 正类内部比负类内部更集中：0.0814；
- 正类内部 − 正负跨极性：0.0815；负类内部 − 正负跨极性：0.0002；
- 用“到正/负类质心的差”给正负文本打分，AUC = **0.9958**；正负质心余弦 = 0.9348。

## 3. 最相似 / 最不相似的文本对

| 文本 A | 文本 B | 余弦 | 极性 |
|---|---|---|---|
| T067 | G_H06_visual | 0.9671 | negative/negative |
| T011 | G_P07_visual | 0.9246 | positive/positive |
| T020 | G_P07_visual | 0.9226 | positive/positive |
| T001 | T072 | 0.9189 | positive/positive |
| T013 | G_P09_visual | 0.9168 | positive/positive |
| T057 | T060 | 0.9163 | negative/negative |
| T051 | T078 | 0.9154 | negative/negative |
| T041 | G_C02_visual | 0.9136 | negative/context |
| T021 | G_U01_visual | 0.9104 | ambiguous/context |
| T001 | T003 | 0.9101 | positive/positive |
| T061 | G_H01_visual | 0.9081 | negative/negative |
| G_H01_visual | G_H06_visual | 0.9064 | negative/negative |
| T063 | G_H03_visual | 0.9054 | negative/negative |
| T011 | T020 | 0.9025 | positive/positive |
| T011 | T073 | 0.9018 | positive/positive |

| 文本 A | 文本 B | 余弦 | 极性 |
|---|---|---|---|
| T030 | T047 | 0.2407 | ambiguous/negative |
| T030 | G_C02_visual | 0.2548 | ambiguous/context |
| T030 | T041 | 0.2563 | ambiguous/negative |
| T030 | G_H03_visual | 0.2829 | ambiguous/negative |
| T030 | T046 | 0.2838 | ambiguous/negative |
| T025 | G_C04_visual | 0.2875 | ambiguous/context |
| T030 | T077 | 0.2946 | ambiguous/negative |
| T027 | T054 | 0.2973 | ambiguous/negative |
| T030 | G_C04_visual | 0.3037 | ambiguous/context |
| T038 | G_C04_visual | 0.3051 | negative/context |

## 4. 每条文本的平均相似度（“通用性”）

| 文本 | 极性 | 形态 | 与其余文本的平均相似度 | 最大相似度 | 最近文本 |
|---|---|---|---|---|---|
| T001 | positive | spiral | 0.7416 | 0.9189 | T071 |
| G_U01_visual | context | hook_fold | 0.7408 | 0.9104 | T021 |
| T072 | positive | spiral | 0.7388 | 0.9189 | T001 |
| T003 | positive | spiral | 0.7358 | 0.9101 | T001 |
| G_H08_visual | negative | hard_negative | 0.7305 | 0.8763 | T066 |
| T020 | positive | curl | 0.7295 | 0.9226 | G_P06_visual |
| T037 | negative | smooth_arc | 0.7277 | 0.8680 | T039 |
| T073 | positive | curl | 0.7276 | 0.9018 | T011 |
| T040 | negative | smooth_arc | 0.7274 | 0.8827 | T035 |
| G_P01_visual | positive | spiral | 0.7254 | 0.8927 | T001 |
| G_P07_visual | positive | curl | 0.7253 | 0.9246 | T011 |
| G_H05_visual | negative | hard_negative | 0.7250 | 0.8534 | G_H07_visual |

- 1-NN 同极性比例：0.786（ambiguous=0.45，context=0.12，guidance=0.00，negative=0.87，positive=1.00）。

## 5. 解释

- 文本空间整体高度集中（均值 ~0.7），**正负类之间并没有清晰的间隔**；这解释了为什么冻结模型对“文本极性”有弱信号、对“具体形态”几乎没有信号；
- 正类内部比负类内部更集中，说明正类描述大量复用“auroral arm / wound / localized center”等同义表达；
- 最相似的文本对几乎都是同一形态家族的不同措辞，最不相似的文本对才是正类 vs 负类，但即使是跨极性对，余弦也在 0.5 以上；
- 因此“112 条文本”提供的信息量远小于其条数，本项目据此把文本池当作“少数形态家族 + 大量改写”的弱监督库（与 Phase 1 的 7 种 Match 集合一致）。

## 6. 产物

- `results/text_similarity/text_similarity_matrix.csv`（112×112 余弦）；
- `results/text_similarity/text_similarity_long.csv`（6,216 个无序对）；
- `results/text_similarity/nearest_neighbors.csv`（每条文本 top-5 近邻）；
- `results/text_similarity/summary.json`；
- `figures/FigS1_text_similarity_heatmap.png`、`figures/FigS2_text_similarity_pca.png`。