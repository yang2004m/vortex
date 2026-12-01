# 消融实验（A0–A8）

同一数据划分、同一候选集、同一训练预算、同一评价代码。A3 vs A4/A4u 是核心因果对照，A3 vs A1 检验“选择性”相对“全类别”的价值，A6/A7 检验文本端适配与表示保持。

| 编号 | 方法 | 配置 | R@5@0.5 | Mean IoU@5 | FPR | Region AUC |
|---|---|---|---|---|---|---|
| A0 | Frozen Qwen | no training | 0.2109 | 0.3420 | 0.4311 | 0.7521 |
| A1 | Original Image Adapter | image-side adapter, all-class pairing | 0.3539 | 0.4615 | 0.4461 | 0.9764 |
| A2 | Original Dual Adapter | image+text adapter, all-class pairing | 0.4616 | 0.4998 | 0.3157 | 0.9774 |
| A3 | Selective Image Adapter | image-side adapter, Match-only pairing | 0.3740 | 0.4781 | 0.2797 | 0.9869 |
| A3h | Selective Image Adapter (Silver-High) | Match-only pairing restricted to Silver-High regions | 0.4499 | 0.4970 | 0.3076 | 0.9853 |
| A3m | Selective Image Adapter (High+Medium) | Match-only pairing restricted to Silver-High + Silver-Medium regions | 0.3740 | 0.4781 | 0.2797 | 0.9869 |
| A4 | Random Image Adapter | count+frequency matched random pairing | 0.4026 | 0.4792 | 0.3036 | 0.9750 |
| A4u | Uniform Random Image Adapter | count-matched uniform random pairing (excluding true pairs) | 0.4271 | 0.4939 | 0.2241 | 0.9859 |
| A5 | Soft Selective Adapter | Match w=1.0 + Partial w=0.25 | 0.2797 | 0.4470 | 0.4793 | 0.9733 |
| A6 | Selective Dual Adapter | image+text adapter, Match-only pairing | 0.4636 | 0.5059 | 0.2952 | 0.9790 |
| A7 | Selective Dual + Preservation | as A6 plus per-vector preservation loss | 0.4700 | 0.5073 | 0.2672 | 0.9911 |
| A8 | Class Prototype Baseline | learnable non-language class prototypes | 0.4710 | 0.5110 | 0.2542 | 0.9945 |

## 读法（由数据直接得出，不是预设结论）

1. **最强方法是 A8（Class Prototype Baseline），R@5@0.5 = 0.4710**；它完全不使用文本，只用可学习的类别原型。
2. **选择性配对（A3 = 0.3740）低于频率匹配随机（A4 = 0.4026）与强随机（A4u = 0.4271），也低于双端方法（A2/A6/A7 = 0.4616/0.4636/0.4700）与类别原型（A8 = 0.4710）；相对 A1 仅高 0.0201（不显著）。**
3. **A3m 与 A3 完全一致**（0.3740）：`Silver-High + Silver-Medium` 已覆盖全部 80 个有配对的正区域，因此该变体等价于 A3；A3h（仅 Silver-High）反而更高（0.4499），说明把高置信度区域之外的弱配对放进细粒度损失会伤害定位。
4. **文本端适配（A2/A6/A7）显著优于纯图像端（A1）**，但与非语言类别原型（A8）无显著差异，说明收益来自“可学习的类别方向”，而不是文本语义。

## 关键对照的逐图配对差（R@5@0.5）

| A | B | Δ 均值 | 95% CI | 改善折数 |
|---|---|---|---|---|
| A3 | A4 | -0.0244 | [-0.0794, +0.0269] | 1 |
| A3 | A4u | -0.0378 | [-0.1066, +0.0368] | 1 |
| A3 | A1 | +0.0222 | [-0.0397, +0.0833] | 3 |
| A1 | A3 | -0.0222 | [-0.0833, +0.0397] | 2 |
| A5 | A4u | -0.1267 | [-0.1905, -0.0598] | 0 |
| A6 | A3 | +0.0622 | [-0.0113, +0.1324] | 3 |
| A7 | A6 | +0.0222 | [-0.0230, +0.0650] | 4 |
| A2 | A1 | +0.0933 | [+0.0222, +0.1613] | 4 |
| A8 | A1 | +0.1000 | [+0.0236, +0.1770] | 5 |
| A8 | A3 | +0.0778 | [+0.0043, +0.1522] | 4 |
| A8 | A7 | -0.0067 | [-0.0464, +0.0346] | 2 |
| A3m | A3 | +0.0000 | [+0.0000, +0.0000] | 0 |
| A3h | A3 | +0.0511 | [-0.0093, +0.1059] | 4 |
| A3 | A0 | +0.1622 | [+0.0741, +0.2512] | 5 |
| A1 | A0 | +0.1400 | [+0.0482, +0.2368] | 5 |

**必须同时阅读的局限**：Codex 的 Match 判定高度退化（80 个进入 P1 的正区域只有 7 种不同的 Match 文本集合），因此 A3 与 A4（频率匹配随机）在构造上高度重合（残余真实配对 98.6%），A3 vs A4 的对比力很弱；真正检验“文本是否正确”的是 A3 vs A4u。