# 消融实验报告（Ablation Report）

> 所有对照保持**模型、图像输入、候选窗口、评价集合**一致：
> 整图/裁剪指标使用同一测试集（245 样本 = 105 涡旋 + 140 非涡旋），
> 定位指标使用同一 105 张涡旋测试图。
> 阈值与超参只在验证集（109 样本）选择。原始数据见 `results/ablation/`。

---

## Table 5 — 消融主表

| ID | 文本方案 | 图像输入 | 指标 | 数值 | 说明 |
|---|---|---|---|---|---|
| A0 | Minimal Prompt | Full Image | E1 Balanced Acc | 0.608 | 简单整图基线 |
| A1 | v0.1 | Full Image | E1 Balanced Acc | **0.657** | 旧知识库整图匹配 |
| A2 | v0.2 判别式 | Full Image | E1 Balanced Acc | 0.510 | 新知识库整图匹配 |
| A2b | v0.2 正向 | Full Image | E1 Balanced Acc | 0.544 | 仅正向文本 |
| B0 | Minimal Prompt | Target Crop | E2 Balanced Acc | **0.811** | 简单局部匹配 |
| B1 | v0.2 判别式 | Target Crop | E2 Balanced Acc | 0.654 | 专业知识局部匹配 |
| C0 | Minimal Prompt | 多尺度 Patch | E3 R@5 (IoU0.3) | 0.686 | 零样本定位基线 |
| C1 | v0.1 | 多尺度 Patch | E3 R@5 (IoU0.3) | 0.600 | 旧知识库定位 |
| C2 | v0.2 正向 | 多尺度 Patch | E3 R@5 (IoU0.3) | 0.438 | 正向形态知识定位 |
| C3 | v0.2 判别式 | 多尺度 Patch | E3 R@5 (IoU0.3) | 0.143 | 正负判别式定位 |
| C4 | v0.2 原型 | 多尺度 Patch | E3 R@5 (IoU0.3) | 0.467 | 原型匹配定位 |
| C5 | Minimal Prompt | Patch（仅 medium） | E3 R@5 (IoU0.3) | **0.771** | 最佳召回配置 |
| C6 | v0.1 | Patch（仅 medium） | E3 R@5 (IoU0.3) | 0.743 | 最佳 R@1/Pointing 配置 |
| D0 | v0.2 判别式 | Patch + Context | E3 R@5 (IoU0.3) | 0.400（α=0.25） | 上下文融合（新知识库） |
| D1 | v0.1 | Patch + Context | E3 R@5 (IoU0.3) | 0.686（α=0.25） | 上下文融合（旧知识库） |

### 附加消融

| 对照 | 配置 | E3 R@5 (0.3) | 结论 |
|---|---|---|---|
| 单尺度 small（64） | v0.2 判别式 | 0.029 | 窗口远小于目标 → 螺旋结构被截断 |
| 单尺度 medium（110） | v0.2 判别式 | 0.410 | 与目标尺度匹配 |
| 单尺度 large（176） | v0.2 判别式 | 0.448 | 覆盖过多背景 |
| 多尺度合并 | v0.2 判别式 | 0.143 | NMS 跨尺度抑制，**劣于最佳单尺度** |
| 最大聚合 vs top-K | v0.2 判别式 / multi | 0.143 → 0.391 | top-3 平均可缓解单窗口噪声 |
| 原始文本数 vs 平衡文本数 | T1（24+/45−）vs T1_balanced（24+/24−），multi | 0.371 → 0.600 | 负类文本数量过多会稀释判别；E1 AUC 同时 0.619 → 0.708 |
| 原图 vs 统一图像增强 | — | 未执行 | 未对图像做任何增强，故无需对照（见 §4） |
| 2B vs 8B | — | 不可执行 | 工作区无 8B 权重 |

---

## 配对比较（同一批测试图像）

Δ = B − A（mean best IoU@5）；bootstrap 95% CI 按**观测日期组**重采样；
McNemar 检验基于 Recall@IoU0.3 的成败配对。

| 配置 A | 配置 B | n | mean IoU A | mean IoU B | Δ IoU [CI95] | McNemar p |
|---|---|---|---|---|---|---|
| C0 Minimal/多尺度 | C3 v0.2 判别式 | 105 | 0.367 | 0.109 | **−0.258** [−0.299, −0.217] | <1e−6 |
| C0 Minimal/多尺度 | C4 v0.2 原型 | 105 | 0.367 | 0.319 | −0.048 [−0.097, −0.001] | 0.004 |
| C0 Minimal/多尺度 | C2 v0.2 正向 | 105 | 0.367 | 0.286 | −0.081 [−0.119, −0.042] | 0.0002 |
| C0 Minimal/多尺度 | C1 v0.1 | 105 | 0.367 | 0.331 | −0.037 [−0.074, −0.000] | 0.093 |
| C0 Minimal/多尺度 | C5 T0/medium | 105 | 0.367 | 0.449 | **+0.081** [0.039, 0.125] | 0.150 |
| C1 v0.1 | C6 T1/原型/medium | 105 | 0.331 | 0.422 | **+0.091** [0.055, 0.130] | 0.0026 |
| C3 v0.2 判别式 | C4 v0.2 原型 | 105 | 0.109 | 0.319 | +0.210 [0.166, 0.251] | 1e−6 |
| C5 T0/medium | C6 T1/medium | 105 | 0.449 | 0.422 | −0.027 [−0.074, 0.018] | 0.711 |
| C5 T0/medium | small-only | 105 | 0.449 | 0.037 | −0.412 [−0.457, −0.368] | <1e−6 |

**要点**
1. 专业知识库（T1/T2/T3）在**所有**图像输入的组合下都没有超过 Minimal Prompt 基线；
   其中 v0.2 判别式（C3）显著**劣于**基线（Δ = −0.258，p < 1e−6）。
2. 单尺度 medium 与多尺度池的差异（C0 vs C5，+0.081 IoU，p=0.15）方向一致但
   McNemar 未达显著，属于“差距存在但不稳定”的证据等级。
3. T1 的原型方法在 medium 尺度上显著优于 T1 多尺度判别式（C1 vs C6，p=0.003），
   说明聚合方式与文本平衡对旧知识库同样重要。

---

## 为什么专业文本库没有带来增益？—— 文本库可分性诊断

对每个文本库计算“类内相似度”与“正负跨类相似度”（text–text cosine）：

| 文本库 | n_pos | n_neg | within-pos | within-neg | cross (pos↔neg) | margin = min(within) − cross |
|---|---|---|---|---|---|---|
| T0 Minimal | 6 | 6 | 0.8972 | 0.8675 | 0.8152 | **+0.0523** |
| T1_balanced | 24 | 24 | 0.7454 | 0.6526 | 0.6552 | −0.0025 |
| T2_balanced | 12 | 12 | 0.7497 | 0.7064 | 0.6877 | +0.0187 |
| T3 | 12 | 8 | 0.7498 | 0.8040 | 0.7550 | −0.0052 |
| T3_balanced | 8 | 8 | 0.7338 | 0.8040 | 0.7466 | **−0.0129** |

**机理**：T3 的正负描述在嵌入空间里几乎不可分（跨类相似度 0.755 ≥ 类内相似度 0.734），
因此 `D = max_V − max_N` 减去的是一个与信号本身高度相关的项，等于把有效信号也一并扣掉。
T0 虽然语言简单，但其正负文本的 margin 最大（+0.052），所以判别式打分最稳定。
这解释了 C3 的崩塌与 A2 的接近随机。

### 补充诊断：文本库“坍缩”到单一吸引子

统计每个 patch 最匹配的文本 ID（T1_balanced，medium 尺度，10,290 个 patch）：

| 排名 | 文本 ID | 占比 | 内容（v0.1 原文） |
|---|---|---|---|
| 1 | T1_T020 | **71.6%** | "A short section of the auroral arc bends back into a hooked form, concentrating its curvature within a localized part of the image." |
| 2 | T1_T012 | 10.1% | "The arc contains a compact rolled bend whose hooked outline is confined to one segment…" |
| 3 | T1_T016 | 7.8% | "A compact inward turn is visible at the edge of an auroral band…" |
| 4 | T1_T001 | 4.6% | "A luminous auroral arm winds around a localized center…" |

每张图的 Top-1 预测中，T1_T020 占 73%（151/206）。

含义：**20 多条形态描述实际上退化成了 1–2 条“吸引子”文本**，
`max` 聚合等价于用单条 prompt 打分；这既解释了“增加知识条目没有增益”，
也说明“Top-K 聚合/原型法”的差异部分来自这种坍缩，而不是真的利用了多条知识。
（同时注意：所有 dominant 文本都是 positive 类，未出现负类支配的情况。）

---

## 失败模式分析

按最佳配置（T0 / A_pos_max / medium）在测试集上统计，IoU 最低的案例：

| image_id | best IoU@5 | top-1 IoU | Pointing | top-1 score | 分组 |
|---|---|---|---|---|---|
| new50_positive_N0002 | 0.000 | 0.000 | 0 | 0.539 | new50 / 中心 |
| original100_target_T0075 | 0.000 | 0.000 | 0 | 0.472 | original100 / 边缘 |
| original100_target_T0084 | 0.000 | 0.000 | 0 | 0.524 | original100 / 边缘 |
| new50_positive_N0032 | 0.000 | 0.000 | 0 | 0.505 | new50 / 边缘 |
| new50_positive_N0015 | 0.002 | 0.000 | 0 | 0.479 | new50 / 中心 |
| original100_target_T0011 | 0.031 | 0.031 | 0 | 0.524 | original100 / 中心 |
| original100_target_T0094 | 0.042 | 0.000 | 0 | 0.521 | original100 / 中心 |
| new50_positive_N0030 | 0.089 | 0.089 | 0 | 0.523 | new50 / 中心 |

可确认的失败机制（均有对应可视化，见 `figure7_failure_cases`）：

1. **平滑弧 / 开放弧被误判为涡旋**：最高响应落在长而亮的弧段上，真涡旋区域响应反而更低。
2. **高亮结构主导响应**：强亮度斑块（如亮弧交汇、亮斑）比形态更吸引模型。
3. **窗口尺度不匹配**：176 px 窗口把涡旋与背景弧一起包住，110 px 窗口切掉螺旋臂的外延部分；
   oracle IoU 上限（large 0.35 / medium 0.59 / small 0.37）直接限制定位精度。
4. **鱼眼投影边缘**：视场边缘结构被压缩，original100 边缘组 R@1 仅 0.333（中心组 0.871）。
5. **背景/暗角偏置（轻度）**：`fov_frac` 与 patch 分数呈微弱负相关（r = −0.11）；
   低覆盖度窗口（fov_frac < 0.5）平均分略高于全覆盖窗口（−0.017 vs −0.024），
   小尺度 top-1 中有 12.9% 落在 fov_frac < 0.3 的窗口。
6. **阈值不可迁移**：图内自适应归一化后假阳率仍 ≈ 1.0，说明模型缺乏绝对存在性校准。

---

## 统计口径

- 置信区间：**事件级 bootstrap**，重采样单位为观测日期组（正样本 92 组 / 负样本 113 组），
  2000 次重采样，2.5%–97.5% 分位。
- 配对检验：同一批测试图像上的 McNemar（Recall@0.3 成败）+ 配对 bootstrap（连续 IoU）。
- 结果文件：`results/ablation/bootstrap_ci.csv`、`paired_comparisons.csv`、
  `text_separability.csv`、`e2_random_crop_control.csv`、`cost.csv`、`cost_measured.json`。

## 计算代价（Table 6）

| 项目 | 实测值 |
|---|---|
| 参数量 | 2,127,532,032（2.13 B） |
| 嵌入维度 | 2048 |
| 精度 / GPU | float16 / RTX 2060（6.44 GB） |
| 峰值显存 | 4.29 GB |
| 整图 440×440 | 0.142 s/图（bs=1）、0.109 s/图（bs=2） |
| GT 裁剪 | 0.017 s/裁剪 |
| patch 64 / 110 / 176 | 0.0131 / 0.0186 / 0.0372 s/patch |
| 文本 | 0.0082 s/text（156 条文本库 1.28 s） |
| 每图窗口数 | 165 / 49 / 16 = 230 |
| 每图 patch 编码（仅局部） | 3.66 s |
| 每图 patch 编码（局部 + 2× 上下文） | 7.32 s |
| 端到端实测 | 8.00 s/图，210 张共 28.1 min |
| 总计编码 patch | 48,232（small 34,582 / medium 10,290 / large 3,360） |

> 若需要扩展到万张量级 ASI 数据，单张 8 s 的滑窗开销意味着
> 1 万张约需 22 GPU·小时（本机），这是该方案最主要的工程瓶颈。
