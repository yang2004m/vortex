# AuroraAlign-MSP：形态感知选择性视觉语言对齐完整实验任务书

## 0. Agent 身份与执行要求

你是一名具有多模态视觉语言模型、深度学习、弱监督学习、统计实验设计、图像定位以及科研工程经验的高级 Research Engineer。

你需要在现有 AuroraAlign 项目基础上，**创建一个新的独立科研实验项目**，使用已经完成的 Codex 原生视觉形态标注和图文相容性审计，研究如何通过形态感知的区域—文本选择性配对，提高地面全天空成像仪（ASI）中的极光涡旋定位效果。

项目名称：

**AuroraAlign-MSP: Morphology-Aware Selective Vision-Language Alignment for Auroral Vortex Localization**

这是面向 SCI 高水平方法论文的科研实验，但所有潜在创新都必须通过实际实验验证，不允许预设模型一定有效。

你需要实际实现代码、执行实验、保存模型权重、输出评价指标与图像可视化，不能只生成实验方案。

---

# 一、工作路径和项目隔离

## 1.1 旧项目根目录

```
D:\success\AuroraAlign
```

旧项目包含：

- Qwen3-VL-Embedding 实验；

- AuroraAlign / AuroraAlign-SP 模型；

- 以前的 Patch Embedding；

- 训练代码与评价脚本；

- 已有目标框、正负 ASI 图像；

- v0.1 和 v0.2 文本知识库；

- 各种基线与实验报告。

首先检查实际目录结构。

不要假设所有文件名固定存在。

## 1.2 Codex 原生视觉标注来源

```
D:\success\AuroraAlign\results\codex_native_vision_20261113
```

这是本轮最重要的数据来源。

预计包含：

- 原生视觉形态标签；

- 354 个区域的审计记录；

- 图像—文本相容性判断；

- 英文视觉描述；

- 需要人工核验的区域；

- 复看一致性测试；

- 审查图集；

- 模型来源审计和质量报告。

必须以实际文件为准，自动识别对应 CSV、JSONL、JSON 和图像文件。

严禁将这套结果直接视为专家确认的 Ground Truth。

## 1.3 新项目目录

在以下位置创建：

```
D:\success\AuroraAlign-MSP
```

这必须是独立目录。

不得直接改写旧项目的：

- 原始 ASI 图像；

- 原人工目标框；

- 原始文本知识库；

- 原模型权重；

- 原 Embedding 缓存；

- 原实验报告；

- Codex 原生视觉标注。

可以复制必要代码，或通过只读配置引用旧项目数据。

如采用符号链接，必须确保新项目不会通过链接意外覆盖原文件。

## 1.4 建议目录结构

```
D:\success\AuroraAlign-MSP\│├── configs\│   ├── paths.yaml│   ├── data.yaml│   ├── pairing.yaml│   ├── model.yaml│   ├── training.yaml│   └── evaluation.yaml│├── data\│   ├── manifests\│   ├── splits\│   ├── text_bank\│   ├── weak_annotations\│   ├── pair_matrices\│   ├── cached_embeddings\│   └── review_subset\│├── src\│   ├── audit\│   ├── data\│   ├── pairing\│   ├── models\│   ├── losses\│   ├── training\│   ├── evaluation\│   ├── visualization\│   └── utils\│├── experiments\│   ├── phase0_audit.py│   ├── phase1_pairing.py│   ├── phase2_frozen_diagnostics.py│   ├── phase3_pilot_train.py│   ├── phase4_full_cv.py│   ├── phase5_semantic_tests.py│   └── phase6_statistical_analysis.py│├── checkpoints\├── predictions\├── results\├── figures\├── reports\├── logs\├── tests\│├── run_all.py├── requirements.txt└── README.md
```

所有路径必须通过配置文件管理，不允许在多个 Python 脚本中重复硬编码绝对路径。

---

# 二、研究问题与预期假设

## RQ1：形态感知配对是否优于全类别配对？

当前 AuroraAlign 可能将所有涡旋区域与所有正类文本同时对齐。

这种监督可能迫使图像适配器忽略 Spiral、Curl、Hook、Fold 等具体形态差异，仅学习共享的正类别方向。

本研究希望检验：

> 使用每个区域实际相容的文本进行选择性对齐，能否改善区域—文本匹配？

## RQ2：选择性配对能否缓解表示退化？

已有实验显示：

- 文本表示的中心化 Effective Rank 可能接近 1；

- 图像表示的中心化 Effective Rank 也可能显著下降；

- 类别判别方向可能主导跨模态训练。

需要验证选择性配对是否能够改变这种现象。

## RQ3：选择性配对是否具有真实的语义贡献？

与数量相同的随机文本配对相比，正确的形态相容性配对是否更好？

这是核心创新归因实验。

## RQ4：选择性配对是否改善实际定位？

最终需要在完整 ASI 图像上评价：

- 目标区域 Recall；

- Mean Best IoU；

- IoU≥0.5；

- 非涡旋图像拒检能力。

## RQ5：软配对与不确定性处理是否有价值？

Codex 标注存在不稳定和不确定性。

需要判断是否采用：

- Match-only；

- Match + Partial；

- 可靠性加权；

- 忽略 Unknown；

能够在不引入大量噪声的情况下改善训练。

---

# 三、Phase 0：项目与数据审计

这是强制阶段。

## 3.1 检查旧项目与新标注

扫描旧项目及 Codex 标注目录，建立完整文件清单。

读取并验证：

- 原图；

- 人工框；

- 视觉形态标签；

- 图文相容性表；

- 文本知识库；

- 训练与测试划分；

- Embedding 缓存；

- 已有 AuroraAlign 模型；

- 当前最强基线配置。

生成：

`reports/phase0_file_inventory.md`

## 3.2 审计 Codex 标注来源

检查每条弱标签是否包含：

- region_id；

- image_id；

- morphology_labels；

- winding_evidence；

- visual_evidence；

- compatibility；

- review_status；

- confidence；

- annotation_source。

如果字段名称不同，可以建立标准化映射，但不能随意填充缺失信息。

为每条标注记录：

```
source_type = codex_native_visionverification_status = unverified
```

不得将模型自报置信度直接视为概率正确率。

## 3.3 审计数量及关联

已有报告称：

- 354 个区域；

- 150 个正类目标框；

- 204 个非涡旋来源区域；

- 112 条文本；

- 39,648 条相容性记录。

检查是否满足：

[  
354\times112=39648  
]

还要验证：

- region_id 唯一；

- text_id 唯一；

- 所有配对可映射回图像；

- 不存在重复区域；

- 是否存在缺失图片；

- 区域坐标是否有效；

- 同一原图是否出现多个区域；

- 图像哈希是否重复。

注意：同一张图衍生的多个 Patch 不属于独立图像。

## 3.4 审计负样本来源

204 个负类来源区域可能采用启发式选择，而不是人工逐框确认。

因此需要区分：

- 图像级可靠负标签；

- 区域级未知形态；

- Codex 视觉形态判断。

不要因为一张图像来自 `0/` 目录，就断言任意局部区域均不存在类似涡旋的可见结构。

## 3.5 固定五折评价协议

优先复用 AuroraAlign-SP 已有五折分组。

但必须检查：

- 是否按日期或事件分组；

- 是否存在相邻帧跨折；

- 是否存在哈希重复跨折；

- 是否存在同一图片不同裁剪跨折；

- 是否把 100 张重复正样本当成独立图像。

使用同样的外层测试折进行公平比较。

所有增强、区域采样及配对监督均继承原图的训练/测试归属。

## 3.6 特别处理全量标注带来的风险

Codex 已经审计全部 354 张图像。

因此：

- Codex 弱标签不能被称为独立专家真值；

- 不能用测试折的相容性判断选择训练文本；

- 不能利用全量审计得到的频率统计决定最终文本类别筛选；

- 如需要根据相容性筛选文本，必须在每个训练折内部重新计算；

- 必须完整披露此前的全量探索性审计。

可以预先固定一套与测试图像无关的文本语法和通用筛选规则，但不能根据测试效果优化规则。

### Phase 0 交付

```
reports/phase0_file_inventory.mdreports/data_leakage_audit.mddata/manifests/region_manifest.csvdata/manifests/text_manifest.csvdata/splits/outer_folds.csv
```

验收条件：数据关系完整、无明显跨折泄漏，能够复现现有基线。

---

# 四、Phase 1：建立形态感知弱监督配对数据库

模块名称：

**Morphology-Aware Pair Construction（MAPC）**

本阶段不要训练模型。

## 4.1 建立统一的相容性编码

每个区域—文本配对定义：

[  
C_{ij}\in{M,P,X,U}  
]

分别表示：

- M：Match；

- P：Partial；

- X：Mismatch；

- U：Unknown。

必须保留原始状态，不得将 Partial、Mismatch 和 Unknown 合并为负类。

## 4.2 强调文本的可观察性

对于每条文本增加：

- morphology_type；

- visual_requirements；

- requires_full_spiral；

- requires_winding_center；

- requires_context；

- temporal_claim；

- physical_interpretation；

- text_role；

- original_source_id。

例如含有 `rotating vortex` 的文本，可能包含静态图片无法支持的时间演化判断，应与纯视觉描述区分。

如果无法自动可靠解析某个字段，应标记 Unknown，不允许凭空填写。

## 4.3 构建四种配对机制

### P0：All-Class Pairing

旧配对方式。

全部正区域都允许匹配全部正类文本。

这是主要基线。

### P1：Selective Match-Only

区域只与 Codex 标记 Match 的文本建立细粒度正配对。

[  
T_i^+=  
{t_j:C_{ij}=M}  
]

如果没有任何 Match：

- 保留区域级类别监督；

- 跳过该区域的细粒度对齐损失；

- 不要强行匹配其他正类文本。

### P2：Count-Matched Random Pairing

对每个区域，随机选择与 P1 相同数量的文本。

随机文本必须从符合预设类别和文本角色的候选池中抽取，避免因随机选择完全无关类别而制造过于容易的对照。

需要同时控制：

- 每区域文本数量；

- 总正配对数量；

- 文本使用频率；

- 区域使用频率；

- 训练迭代数。

至少运行多个随机配对种子。

这是最重要的因果归因基线。

### P3：Soft Selective Pairing

Match 使用较高权重。

Partial 使用较小权重。

Mismatch 和 Unknown 暂不参与细粒度监督。

初始参考：

[  
w(M)=1  
]

[  
w(P)=0.25  
]

但这些权重仅为实验起点，必须在内层验证中选择。

不得把模型的原始 confidence 当作经过概率校准的监督权重。

## 4.4 可选可靠性分层

根据：

- winding_evidence；

- repeated annotation consistency；

- contrast；

- context_needed；

- review_status；

构建：

- Silver-High；

- Silver-Medium；

- Silver-Low；

- Unknown。

这只是训练样本选择策略，不代表标签真值等级已经由专家确认。

建议先比较：

- 不做可靠性筛选；

- 只用 Silver-High；

- Silver-High + Medium。

筛选规则在训练折内固定。

不要通过外层测试结果选择可靠性阈值。

## 4.5 生成配对矩阵

输出：

```
data/pair_matrices/    original_compatibility.csv    standardized_pairs.csv    pairing_p0.csv    pairing_p1.csv    pairing_p2_seed0.csv    pairing_p2_seed1.csv    pairing_p2_seed2.csv    pairing_p3.csv
```

此外，每个训练折都需要有独立配对记录：

```
fold_0/train_pairs.csvfold_1/train_pairs.csv...fold_4/train_pairs.csv
```

所有配对应能通过 region_id 和 text_id 追溯。

---

# 五、Phase 2：冻结 Qwen 的图文配对诊断

模块名称：

**Frozen Cross-Modal Compatibility Diagnostic**

这一阶段不训练任何模型。

## 5.1 复用已缓存 Embedding

优先复用当前 Qwen3-VL-Embedding-2B 的图像和文本向量。

检查：

- 模型名称；

- 模型权重版本；

- 任务指令；

- 图像预处理；

- 目标区域裁剪；

- Embedding 维度；

- 是否 L2 归一化。

如果配置不匹配，重新生成对应缓存。

## 5.2 计算相似度

\cos(f_I(P_i),f_T(T_j))  
]

对于每个区域分别统计：

- Match 的相似度；

- Partial 的相似度；

- Mismatch 的相似度；

- Unknown 的相似度。

生成分布图。

## 5.3 关键分析

对于一个同时具有可信 Match 和 Mismatch 的区域，计算：

\operatorname{Agg}*{j:C*{ij}=X}S_{ij}  
]

同时比较：

- 最大值；

- 平均值；

- Top-K 平均；

- 数量匹配采样。

由于 Mismatch 仍是弱标签，不得将 (\Delta_i>0) 直接解释为真实语义理解。

可以报告它与 Codex 审计结果的一致程度。

## 5.4 文本吸引子分析

统计每条文本成为最高相似度文本的次数。

检查：

- 是否少数文本吸引大量 Patch；

- 是否与文本长度相关；

- 是否与原始向量质心方向相关；

- 是否由共同的 auroral arc 语义造成；

- 不同文本聚合方式是否改变结果。

## 5.5 输出

```
results/frozen_compatibility.csvresults/text_attractor_statistics.csvfigures/frozen_similarity_distributions.pngfigures/text_frequency_histogram.pngreports/phase2_frozen_diagnostic.md
```

### Gate 2

回答：

1. 冻结模型是否已经具有一定细粒度形态匹配信号？

2. Match 和 Mismatch 是否存在系统性得分差异？

3. 哪些文本难以与任何图像建立稳定匹配？

4. 是否值得继续训练选择性配对适配器？

即使冻结模型没有明显优势，也允许继续进行小规模训练试验，但必须将结果标为探索性。

---

# 六、Phase 3：开发选择性跨模态对齐模型

模块名称：

**Selective Local Vision-Language Adapter（SLVA）**

## 6.1 保留基础编码器

使用：

**Qwen3-VL-Embedding-2B**

冻结全部基础权重。

暂不引入新的视觉编码器。

初始实验只训练小型适配器。

## 6.2 初始模型

优先使用此前表现稳定的图像端轻量残差适配器。

图像向量：

[  
z_i=f_I(P_i)  
]

适配后：

[  
\hat z_i=  
\operatorname{Norm}(z_i+g_I(z_i))  
]

文本：

[  
t_j=f_T(T_j)  
]

初期保持冻结。

后续再尝试双端适配。

## 6.3 保留区域类别监督

原有可靠的区域级标签提供基础目标识别信号：

[  
\mathcal L_{\mathrm{region}}  
]

需要沿用已核查的正负区域定义及 Ignore 规则。

这有助于防止选择性弱监督导致原有定位能力显著退化。

## 6.4 选择性图文对齐损失

对于区域 (i)，构建：

[  
T_i^+={t_j:C_{ij}=M}  
]

定义：

-\log  
\frac{  
\sum_{j\in T_i^+}  
\exp(s_{ij}/\tau)  
}{  
\sum_{j\in T_i^+\cup T_i^-}  
\exp(s_{ij}/\tau)  
}  
]

其中：

- (T_i^+) 是可靠性筛选后的候选正配对；

- (T_i^-) 必须具有明确有效的负配对依据；

- Unknown 不参与损失；

- 没有正配对的区域跳过该项损失。

注意：

如果 Mismatch 并未经过足够核验，不要简单将所有 Mismatch 当作强负例。

可以优先使用已有可靠的类别级负描述，细粒度 Mismatch 仅在质量检查后纳入。

## 6.5 软配对损失

为 Match 与 Partial 引入非负权重。

可以采用加权多正样本对比损失，避免不同区域的文本数量差异造成训练权重偏差。

要求：

- 每区域损失归一化；

- 不让拥有更多 Match 文本的区域天然拥有更大梯度；

- 合理处理没有 Match 的区域；

- 不把 Unknown 默认设为 0 类；

- 不允许使用测试区域的配对信息训练。

## 6.6 表示保持

增加可选逐向量保持损失：

\frac1N  
\sum_i|\hat z_i-z_i|_2^2  
]

文本端适配时，增加对应的文本表示保持。

完整损失：

[  
\mathcal L=  
\mathcal L_{\mathrm{region}}  
+  
\lambda_p\mathcal L_{\mathrm{selective}}  
+  
\lambda_r\mathcal L_{\mathrm{pres}}  
]

必须从 (\lambda_p=0) 的类别监督基线开始比较。

所有权重在训练折内部验证选择。

## 6.7 避免表示坍缩

每个 Epoch 监测：

- Image Effective Rank；

- Text Effective Rank；

- 正负类内余弦；

- 类间质心余弦；

- 相似度分布；

- 原型吸引现象；

- 训练与验证定位性能。

如果文本端冻结，需说明文本向量的 Effective Rank 不会因为训练而改变。

不要将这一性质错误地解释成新方法成功避免了文本坍缩。

---

# 七、Phase 4：核心消融实验

所有实验必须使用相同候选区域、数据划分、评价协议和可比较的训练预算。

## 7.1 必须实现的实验组

| 编号 | 方法                          | 配对方式        | 文本适配 |
| ---- | ----------------------------- | --------------- | -------- |
| A0   | Frozen Qwen                   | 无训练          | 否       |
| A1   | 原始 Image Adapter            | 全类别          | 否       |
| A2   | 原始 Dual Adapter             | 全类别          | 是       |
| A3   | Selective Image Adapter       | Match-only      | 否       |
| A4   | Random Image Adapter          | 数量匹配随机    | 否       |
| A5   | Soft Selective Adapter        | Match + Partial | 否       |
| A6   | Selective Dual Adapter        | Match-only      | 是       |
| A7   | Selective Dual + Preservation | Match-only      | 是       |
| A8   | Class Prototype Baseline      | 非语言类别原型  | 不适用   |

A3 与 A4 是最重要的对照。

A3 与 A1 用于检验选择性配对相对全类别监督的价值。

A6 与 A3 用于判断训练文本适配器是否带来独立收益。

## 7.2 公平控制

对每个实验：

- 相同原始图像；

- 相同候选区域；

- 相同训练折；

- 相同学习率搜索范围；

- 相同优化器和训练预算；

- 相同文本候选池；

- 相同检测阈值选择流程；

- 相同 NMS；

- 相同评价代码。

A3 与 A4 还需额外控制：

- 每区域配对数量；

- 文本 ID 使用频率；

- 区域使用频率；

- 正负比例；

- 实际更新步数。

## 7.3 先执行小规模试验

建议先选一个训练折，运行：

- A1；

- A3；

- A4；

- A5。

每组运行至少两个随机种子。

先确认：

- 损失正常收敛；

- 样本没有泄漏；

- 相似度分布合理；

- 选择性配对不是简单减少样本数量；

- 预测框坐标正确。

通过检查后，再扩展到完整五折。

---

# 八、Phase 5：完整五折评价

## 8.1 外层测试协议

优先复用旧项目固定五折。

如发现旧划分存在严重泄漏，应纠正后重新运行全部基线，而不是只让新方法使用更严格的数据划分。

## 8.2 主要定位指标

报告：

- Recall@1 IoU≥0.3；

- Recall@5 IoU≥0.3；

- Recall@5 IoU≥0.5；

- Recall@5 IoU≥0.75；

- Mean Best IoU@5；

- Median Best IoU@5；

- Pointing@1；

- 图像级 FPR。

如标注完整性允许，增加 AP50 和 mAP50-95。

## 8.3 语义指标

报告：

- 图像—文本匹配 Margin；

- Match 与 Mismatch 相似度分布；

- 文本条件热力图差异；

- 文本等价改写稳定性；

- 语义反事实排序；

- 文本及图像 Effective Rank。

对于自动相容性标签，只能称为与弱标签的一致性，不能称作专家级 Grounding Accuracy。

## 8.4 统计分析

采用同一图像、同一事件组的配对比较。

优先：

- 按真实独立事件聚类 Bootstrap；

- 无事件信息时按日期组聚类；

- 多随机种子重复；

- 输出 95% 置信区间。

避免仅对五个折均值进行 Bootstrap 得到过强结论。

---

# 九、Phase 6：文本条件定位与反事实实验

## 9.1 研究目标

检验选择性配对是否真正使不同科学文本控制不同的视觉区域响应。

## 9.2 固定模型

对同一图像，在保持图像、候选区域及模型权重不变的情况下，替换文本：

1. Localized spiral winding；

2. Compact curl；

3. Hook-shaped returning bend；

4. Smoothly curved arc；

5. Crossing auroral arcs；

6. Bright diffuse auroral emission。

记录：

- 各文本下 Top-K 区域；

- Heatmap；

- 文本相似度；

- 区域排名；

- Top-1 框移动；

- Top-5 区域重合率。

## 9.3 语义判断

重点区分：

- 文本改变后是否有响应变化；

- 响应变化是否符合图像可见形态。

不能仅因为不同描述产生不同热力图，就声称模型理解了科学文本。

对于缺少可靠细粒度真值的区域，只做定性解释或弱标签一致性分析。

## 9.4 关键对照

比较：

- 原始全类别配对；

- Selective Match-only；

- Count-matched Random；

- Soft Selective；

- Selective + Preservation。

如果选择性配对只提高粗定位但没有改善正确的文本条件响应，则应调整方法贡献表述。

---

# 十、Phase 7：是否需要新增方法模块？

只有在 A3 相对于 A4 和 A1 显示稳定收益之后，才考虑新增更复杂的模块。

候选方向：

**Morphology-Aware Text Prototype Aggregation**

不再对所有正类文本求简单平均，而是根据区域特征对适合的文本进行动态选择。

但这一阶段必须保持真正的测试时图像输入。

禁止使用测试集 Codex 相容性标签选择文本。

可以设计：

[  
a_{ij}=  
\operatorname{softmax}_j  
\left(  
\frac{\hat z_i^\top\hat t_j}{\tau}  
\right)  
]

再形成：

\sum_j a_{ij}\hat t_j  
]

这里的动态权重必须由模型在推理时预测，不能直接从测试图像的自动标注读取。

并与：

- 固定平均原型；

- 固定最大相似度；

- Top-K 文本聚合；

- 学习式文本注意力；

公平比较。

如果该模块没有带来可重复收益，不应纳入最终方法。

---

# 十一、论文级可视化

最终至少生成以下图表。

### Figure 1：AuroraAlign-MSP 架构

原始图像、候选 Patch、文本库、选择性配对、跨模态适配及定位输出。

### Figure 2：实际 ASI 形态与科学文本

展示 Curl、Hook、Bend、明确 Spiral 和不确定区域的实例。

所有示例应标注是否专家确认或 Codex 弱标签。

### Figure 3：区域—文本配对矩阵

显示旧全类别配对与新选择性配对的差别。

### Figure 4：冻结 Qwen 相似度

Match、Partial、Mismatch 的相似度分布。

### Figure 5：选择性配对对表示退化的影响

训练前后 Effective Rank、类内相似度、类别质心等。

### Figure 6：核心消融实验

A1、A3、A4、A5 的定位性能及统计差异。

### Figure 7：文本条件热力图

同一张 ASI 图在不同文本条件下的区域响应。

### Figure 8：定位效果比较

原始模型、选择性配对、随机配对的真实预测框。

### Figure 9：失败案例

分析弱标签错误、图像低对比度、框尺寸偏差及文本语义不匹配。

---

# 十二、交付文件

## 12.1 代码

完整可复现的新实验项目，包含：

- 数据加载；

- 配对构建；

- 模型训练；

- 相似度计算；

- 候选定位；

- 评价指标；

- 统计分析；

- 可视化；

- 单元测试。

## 12.2 数据

输出标准化配对 CSV 和 JSONL。

所有数据必须可追溯至原图与原 Codex 审计记录。

## 12.3 模型

保存：

- 各折适配器权重；

- 各种子权重；

- 训练配置；

- 最优 Epoch；

- 验证日志。

## 12.4 预测

保存：

- 每图全部候选；

- 每候选相似度；

- Top-K 框；

- 后处理框；

- 图像级拒检分数。

## 12.5 结果报告

至少包含：

```
reports/    phase0_file_inventory.md    data_leakage_audit.md    weak_pairing_statistics.md    frozen_compatibility_diagnostic.md    pilot_experiment.md    full_cv_results.md    text_conditioned_grounding.md    representation_analysis.md    ablation_study.md    statistical_analysis.md    failure_case_analysis.md    final_research_conclusions.md
```

## 12.6 结果总览

生成：

`results/final_comparison.csv`

以及：

`reports/EXECUTIVE_SUMMARY_中文.md`

总结必须包括：

- 哪些实验真正完成；

- 哪些只完成了代码；

- 哪些无法执行；

- 所有关键定量结果；

- 当前最强方法；

- 失败与局限；

- 下一阶段建议。

---

# 十三、项目验收标准

## Gate 0：数据完整

确认原始图像、标注框、文本、弱相容性记录和五折划分完整。

## Gate 1：配对正确构建

确保 Match、Partial、Mismatch、Unknown 被正确处理。

随机配对严格控制数量和频率。

## Gate 2：冻结诊断完成

判断已有 Qwen 空间中是否存在形态相容性信号。

## Gate 3：选择性配对有效

在相同训练预算下，比较：

[  
A3>A4  
]

以及：

[  
A3>A1  
]

这里的不等式应由预先规定的主要评价指标和统计结果判断，不是要求所有单项指标都必须高于基线。

若未通过，不得强行宣称形态感知监督有效。

## Gate 4：多模态贡献成立

选择性配对必须在至少一项可验证的文本条件匹配指标上优于随机配对或非语言原型，并保留有效的区域定位能力。

## Gate 5：定位收益成立

主要关注：

[  
\Delta Recall@5_{\mathrm{IoU}\ge0.5}  
]

以及：

[  
\Delta MeanBestIoU@5  
]

同时记录 FPR 是否恶化。

## Gate 6：结果可靠

全部主要结论基于统一数据划分、多个随机种子以及可追溯预测结果。

---

# 十四、最终执行顺序

请严格按下面顺序实际开展实验：

**Step 1**

创建：

```
D:\success\AuroraAlign-MSP
```

检查源目录，不修改旧项目。

**Step 2**

完成 Phase 0 数据与来源审计。

**Step 3**

读取全部 Codex 原生视觉标注，建立标准化配对库。

**Step 4**

执行冻结 Qwen 图文相容性诊断。

**Step 5**

实现 A1、A3、A4、A5 的单折小规模训练，保存全部预测。

**Step 6**

比较选择性配对与数量匹配随机配对，确认存在值得进一步验证的信号。

**Step 7**

实施完整五折、多随机种子实验。

**Step 8**

完成文本条件定位、语义反事实和表示退化分析。

**Step 9**

根据真实结果决定是否加入动态文本聚合模块。

**Step 10**

输出所有报告、代码、模型和可视化。

---

# 十五、禁止事项

不得：

- 覆盖原始 ASI 图片和人工标注；

- 修改 Codex 原生视觉审计文件；

- 将自动 Match 直接当作专家真值；

- 使用测试折配对标签选择训练文本；

- 使用测试图像反向调整阈值；

- 把 Unknown 当作负样本；

- 把所有 Mismatch 自动作为高置信困难负样本；

- 混合不同 Qwen 版本的 Embedding；

- 使用随机生成的向量冒充 Qwen 输出；

- 仅凭文本 Effective Rank 变化声称创新成功；

- 仅凭热力图改变声称理解了形态语义；

- 仅挑选最佳随机种子报告；

- 没有实际运行就声称实验完成；

- 虚构训练结果或 SCI 论文贡献。

---

# 十六、最终科研目标

本实验最重要的三个问题是：

**1. 形态正确的区域—文本配对，是否比类别级全配对具有更强的跨模态表达能力？**

**2. 这种优势是否来自图文语义相容性，而不是减少配对数量、改变训练样本频率或引入更多监督？**

**3. 这种对齐机制是否真正改善完整 ASI 图像的涡旋定位与拒检？**

如果三项成立，可以考虑将 AuroraAlign-MSP 作为正式论文方法的核心。

如果只改善文本相似度、不改善定位，应诚实报告，并进一步研究文本条件定位机制。

如果选择性配对与随机配对表现相同，则应重新审视 Codex 弱标注的质量及图文配对损失设计，而不是继续增加网络复杂度。

现在开始执行 Phase 0，建立独立项目并开展真实实验。
