# AuroraAlign-ECPR 完整科研实验任务书

**项目名称：** AuroraAlign-ECPR

**英文名称：** Evidence-Constrained Pairwise Ranking for Auroral Vortex Localization

**中文名称：** 面向极光涡旋定位的科学证据约束成对偏好排序框架

**硬件环境：** 单卡 NVIDIA GPU，48GB 显存，云服务器

**核心模型：**

- Qwen3-VL-4B-Instruct：视觉形态比较教师；

- Qwen3-VL-Embedding-2B：冻结图文特征提取与学生模型输入；

- 原有非语言类别原型 D8：必须保留的强定位基线。

**最终目标：**

在不增加 ASI 图像、不重新编写现有 112 条科学文本的前提下，验证科学知识条件下的视觉成对推理是否能够提高极光涡旋候选框的空间排序能力，并进一步研究不确定性偏好图排序及轻量蒸馏。

本项目既是算法开发任务，也是严格的科研假设验证任务。

不要预设新方法一定有效。所有结果必须来自实际运行，并保存完整证据。

---

# Part I：项目背景与研究目标

## 1. 数据背景

现有研究数据约包括：

- 150 张有人工 Bounding Box 的正类 ASI 图像；

- 204 张图像级负类 ASI 图像；

- 图像尺寸约 440×440；

- 112 条已有科学形态描述；

- 已有多尺度候选框和区域 Embedding；

- 已有按事件/日期分组的五折评估；

- 已有 Codex 弱形态审计。

必须从真实数据清单核实以上数量，特别检查不同目录中的重复图像。

正类框可能标注的是事件相关的局部 Hook、Curl、Fold、Arc Return，而不一定是完整可见的螺旋。

不能仅以“完整旋涡形态”作为唯一正类形态定义。

## 2. 既有实验给出的依据

之前实验显示：

- Qwen 图文公共方向抑制没有稳定收益；

- 自由文本描述与 Embedding 相似度没有提升严格定位；

- HVRG 生成的长 JSON 存在严重截断；

- 最终融合通常回退到非语言原型 D8；

- 正确候选在许多图像中已经存在，但排名不佳；

- D8 Top-10 的 IoU≥0.5 Oracle 覆盖率曾达到约 82%；

- 全候选 Oracle 覆盖率约为 88%。

这些历史数字用于提出研究假设，正式实验前必须重新核查实际候选与预测文件。

## 3. 本项目必须回答的问题

RQ1：Qwen3-VL-4B-Instruct 能否在低对比度 ASI 候选之间识别有用的形态差异？

RQ2：直接成对比较是否优于独立 Patch Caption 相似度？

RQ3：原有科学文本提供的形态判据是否改善成对比较，而不只是诱导模型使用特定术语？

RQ4：带平局和弃权机制的偏好图，能否提升 Top-K 定位？

RQ5：4B 的偏好能否补充 D8 原始区域评分？

RQ6：比较结果能否蒸馏为低成本的图文条件学生排序器？

RQ7：如果最终性能改善，该增益来自 4B 的视觉能力、科学文本、候选图结构，还是额外计算预算？

---

# Part II：工程环境与项目组织

## 4. 新项目路径

创建：

```
/home/ubuntu/AuroraAlign-ECPR
```

如果云服务器实际使用其他工作目录，可以修改配置路径，不允许把该路径硬编码在所有脚本中。

原有 Windows 工程：

```
D:\success\AuroraAlignD:\success\AuroraAlign-MSPD:\success\AuroraAlign-CSDMD:\success\AuroraAlign-CDGD:\success\AuroraAlign-HVRG
```

迁移时需要确认：

- 数据是否完整；

- 原始文件哈希是否一致；

- 人工框是否一致；

- 训练折划分是否一致；

- 模型权重是否一致；

- 预处理是否一致；

- 旧评估代码能否复现。

原始工程只读。

## 5. 推荐目录

```
AuroraAlign-ECPR/├── configs/│   ├── environment.yaml│   ├── data.yaml│   ├── models.yaml│   ├── proposals.yaml│   ├── pair_selection.yaml│   ├── teacher_prompts.yaml│   ├── graph_ranking.yaml│   ├── distillation.yaml│   └── evaluation.yaml│├── data/│   ├── manifests/│   ├── splits/│   ├── knowledge_base/│   ├── proposal_cache/│   ├── teacher_pairs/│   └── embeddings/│├── src/│   ├── models/│   │   ├── qwen4b_teacher.py│   │   ├── qwen2b_embedder.py│   │   ├── student_ranker.py│   │   └── calibration.py│   ││   ├── prompts/│   │   ├── neutral_comparison.py│   │   ├── morphology_comparison.py│   │   ├── knowledge_conditioned.py│   │   └── coverage_comparison.py│   ││   ├── pairs/│   │   ├── graph_builder.py│   │   ├── hard_pairs.py│   │   ├── geometric_pairs.py│   │   └── active_selection.py│   ││   ├── ranking/│   │   ├── win_count.py│   │   ├── bradley_terry.py│   │   ├── abstention.py│   │   └── graph_fusion.py│   ││   ├── losses/│   ├── evaluation/│   ├── visualization/│   └── utils/│├── experiments/│   ├── phase0_environment.py│   ├── phase1_data_audit.py│   ├── phase2_pair_dataset.py│   ├── phase3_teacher_probe.py│   ├── phase4_knowledge_conditioning.py│   ├── phase5_graph_ranking.py│   ├── phase6_uncertainty.py│   ├── phase7_distillation.py│   ├── phase8_full_cv.py│   └── phase9_mechanism.py│├── tests/├── checkpoints/├── teacher_outputs/├── predictions/├── results/├── figures/├── reports/└── README.md
```

所有程序必须可通过配置和命令行重现。

---

# Part III：48GB GPU 部署要求

## 6. 环境确认

首先运行：

```
nvidia-smipython --version
```

记录：

- GPU 型号；

- 显存大小；

- CUDA Driver；

- CUDA Runtime；

- PyTorch；

- Transformers；

- vLLM；

- FlashAttention；

- qwen-vl-utils。

48GB 显存不等于已经保证所有模型能在任意多图输入和 Batch Size 下稳定运行。

必须实际测量。

## 7. Qwen3-VL-4B-Instruct 部署

优先使用官方 BF16 权重：

```
Qwen/Qwen3-VL-4B-Instruct
```

优先采用以下策略：

### 方案 A：Transformers

用于：

- 功能验证；

- 模型输出检查；

- 多图输入测试；

- 准确控制提示词；

- 单元测试。

### 方案 B：vLLM

用于：

- 批量多图推理；

- 提高吞吐；

- 结构化输出；

- 长时间运行。

先按照当前官方支持情况验证 vLLM 是否能正确处理双图或三图输入，再选择正式后端。

不得因为 vLLM 与 Transformers 输出不同，就未经对照直接混用生成缓存。

## 8. 初始推理配置

建议从以下设置开始：

```
teacher:  model: Qwen/Qwen3-VL-4B-Instruct  dtype: bfloat16  quantization: none  do_sample: false  max_new_tokens: 128  image_inputs_per_pair: 2  batch_size: auto_benchmark  use_cache: true
```

以上只是初始配置。

如果启用严格 JSON 结构化输出，应优先使用推理引擎实际支持的约束解码能力。

不能仅仅通过提示词宣称 JSON 格式有保证。

如果输出被截断，记录失败并调整上限，不允许直接从不完整 JSON 中提取字段后当成成功结果。

## 9. 图像输入预算

最小版本一次比较输入：

- Patch A；

- Patch B。

扩展版本输入：

- Patch A；

- Patch B；

- 由原图生成的候选局部上下文视图。

对于两个区域的空间关系，需要保留原图坐标及其相对位置。

正式实现应记录：

- 图像原始尺寸；

- 每个 Patch 的原始坐标；

- 裁剪尺寸；

- Processor 后的视觉 Token 数；

- 多图输入顺序；

- 实际显存；

- 推理速度。

优先测试 Batch Size：

1、2、4、8、16。

必须根据实际 GPU 运行结果动态选择，不保证所有配置均能运行。

建议显存峰值保留一定安全余量，不要长期以接近 100% 显存占用运行正式任务。

## 10. Embedding-2B 部署

模型：

```
Qwen/Qwen3-VL-Embedding-2B
```

建议先离线生成所有候选视觉 Embedding 与科学文本 Embedding。

主训练阶段只读取缓存。

为节约显存，优先采用阶段式部署：

1. 运行 Embedding-2B 并缓存特征；

2. 释放该模型；

3. 运行 4B 生成成对偏好；

4. 释放该模型；

5. 训练图排序器或学生模型。

48GB 环境下可以测试两个模型同时加载，但这不是必要条件。

必须确认 Embedding-2B 使用官方正确的池化和预处理方法，不要随意将生成模型最后一个 Token 的隐藏状态当成等价的官方 Embedding。

---

# Part IV：数据与评价协议

## 11. 严格外层五折

采用已有的分组五折方案。

检查：

- 事件级重复；

- 自然日跨折；

- 目录重复图像；

- 同一图的不同裁剪；

- 同一图的多个候选；

- 同一图的多个生成结果。

同一原图的所有数据必须属于同一折。

## 12. 强基线

必须复现：

- Frozen Qwen；

- Image Adapter；

- Dual Adapter；

- 非语言类别原型 D8；

- HVRG 中的独立描述排序；

- 可行时 CDG 原有冻结比较基线。

主要对照为 D8。

由于过去不同工程的 D8 结果存在不同数值，必须以本次统一数据划分、候选池及评价协议下重新生成的预测为准。

## 13. 候选池配置

主实验：

```
proposal_pool:  primary_top_n: 10  extensions: [20, 40]  full_pool_diagnostics: true
```

Top-10 必须使用开发折选择的固定候选筛选规则。

候选选择可综合：

- D8 原始得分；

- NMS 或空间去重；

- 多尺度覆盖；

- 候选中心位置；

- 空间多样性。

不得使用测试人工框选择送给 4B 的候选。

## 14. 候选覆盖率先验诊断

分别计算：

[  
\operatorname{Coverage}(N)=  
\frac{1}{N_+}  
\sum_{k=1}^{N_+}  
\mathbf 1  
\left[  
\max_{i\in B_k^{(N)}}  
\operatorname{IoU}(b_i,b_k^{gt})\ge0.5  
\right]  
]

其中 (N_+) 是有标注正图数量。

报告：

- Top-5；

- Top-10；

- Top-20；

- Top-40；

- 全候选；

的 Oracle 覆盖率。

这些指标只用于分析候选池的几何可达性；实际选参不得查看外层测试折 Oracle。

---

# Part V：科学文本的使用方式

## 15. 保留现有 112 条科学文本

禁止重新编写完整科学文本库。

允许读取其原始内容与已有元数据。

构造一份：

```
data/knowledge_base/morphology_criteria.yaml
```

这一文件不是重新编写 112 条文本，而是对已有文本进行**索引、分组和可解释比较维度抽取**。

所有维度必须引用真实原始 Text ID。

## 16. 建议研究的形态维度

根据原有文本实际内容确认是否支持：

1. 局部折返；

2. 钩状弯曲；

3. 短尺度卷曲；

4. 可见卷绕；

5. 弧线连续性；

6. 交叉与折返的区别；

7. 局部曲率集中；

8. 扩散与结构化弧线的区别。

这些维度不是互斥类别。

例如 Hook 和 Curl 可能同时出现。

不能把缺少完整 Spiral 当成排除涡旋候选的依据。

## 17. 知识库审计

必须记录：

- 每个维度对应的原始文本 ID；

- 每个维度包含多少描述；

- 正类和负类文本是否存在语义重叠；

- 哪些描述过于抽象；

- 哪些维度缺乏可靠视觉依据。

不允许按照外层测试集效果筛选形态维度。

对于缺少文本依据的维度，不强行加入。

---

# Part VI：成对候选构造

## 18. 比较图定义

对一张图像的候选：

[  
V={b_1,\ldots,b_N}  
]

构建候选比较图：

[  
G=(V,E)  
]

其中：

[  
(i,j)\in E  
]

表示需要比较候选 (i,j)。

主实验初始：

[  
N=10  
]

每张图约 15–20 条边。

必须保证图连通。

如果连通性不足，应使用确定性的补边策略。

## 19. 成对选择策略

实现五种方法。

### P0：随机连通图

作为图结构基线。

### P1：D8 分数接近的困难对

优先比较：

[  
|s_i^{D8}-s_j^{D8}|  
]

较小的候选。

### P2：空间分离竞争对

优先比较位于不同区域的高分候选。

### P3：重叠尺度竞争对

比较空间重叠但尺寸不同的候选。

### P4：混合稀疏图

推荐主方法。

由以下边构成：

- 保证连通的基础边；

- 分数相近的困难边；

- 空间分离边；

- 重叠尺度边。

所有策略必须控制相同的边数预算。

## 20. 两种比较任务必须分开

### Task M：形态证据比较

问题：

A 与 B 中，哪个具有更清晰的局部折返、卷曲或相关形态证据？

适用于空间分离候选。

### Task C：目标覆盖完整度比较

问题：

A 与 B 中，哪个候选更完整地呈现同一可见局部结构？

适用于高度重叠、可能观察同一个结构的候选。

不能把 Task M 和 Task C 的输出未经校准直接视为同一种偏好。

原因是：

**具有更强形态证据的候选，并不必然具有更高人工框 IoU。**

Task C 也不能单凭“看到更完整的极光弧”保证预测框与人工标注一致。

应单独验证两类判断和 IoU 偏好的相关程度。

## 21. 成对监督目标

在训练和内部验证数据上，可使用人工框进行诊断。

对于正图候选 (i,j)：

## \operatorname{IoU}(b_i,b_{gt})

\operatorname{IoU}(b_j,b_{gt})  
]

当差值大于内部预设阈值 (\delta) 时，才生成具有明确排序差异的 IoU 偏好标签。

差值过小的候选标为 IoU-near-tie。

注意：

- IoU 偏好是定位监督；

- 4B 形态偏好是视觉证据判断；

- 二者不是同一种标签。

不得把模型选择了 IoU 较低的框，直接解释为形态判断错误。

负图没有人工目标框，不能凭空生成 IoU 排序真值。

---

# Part VII：Qwen3-VL-4B-Instruct 成对视觉教师

## 22. 输出格式

强制使用短结构化输出。

首版：

```
{  "winner": "A",  "evidence_type": "local_return",  "evidence": "A shows a visible returning arc; B is smoothly curved.",  "visibility": "clear"}
```

允许：

```
{  "winner": "tie",  "evidence_type": "ambiguous",  "evidence": "Both regions show similar bending without a clear return.",  "visibility": "uncertain"}
```

合法 winner：

```
ABtieuncertain
```

不能强迫模型二选一。

## 23. Prompt A：无科学文本的普通视觉比较

```
You are comparing two candidate regions from thesame all-sky auroral image.Image A and Image B are separate candidate crops.Compare only visible local morphology.Look for:- localized arc bending;- returning or hook-shaped structure;- compact curl or winding evidence;- arc continuity;- misleading crossings;- diffuse versus structured emission.Which region has stronger visible evidence of alocalized returning or curled auroral structure?Do not infer temporal motion.Do not assume a complete spiral must exist.Do not choose a region merely because it is brighter.Do not use its position as evidence.If neither region clearly dominates, answer tie.If the visual evidence is insufficient, answer uncertain.Return only a short valid JSON object with:winner, evidence_type, evidence, visibility.
```

## 24. Prompt B：证据类型约束比较

此版本不引入 112 条文本，只规定视觉证据类型。

保持图像输入与 Prompt A 相同。

重点比较：

- 局部折返；

- 曲率集中；

- 连续性；

- 交叉与卷绕区别。

要求输出明确可见证据。

此版本用于判断结构化提示本身的价值。

## 25. Prompt C：科学知识条件比较

从现有 112 条科学文本中，按训练折预先确定的规则选择相关形态判据。

输入原始科学文本或其未经改变的原文片段，必须保存 Text ID。

提示词：

```
You are comparing two candidate regions fromthe same scientific all-sky auroral image.Use the following scientific morphology descriptionsas comparison criteria, not as facts about either region:{original_scientific_texts}Compare Image A and Image B according to visibleevidence related to these descriptions.Do not assume that either region satisfies the criteria.Do not infer motion or event-level classificationfrom a single image.A localized hook, partial curl, or arc return maybe relevant even when no complete spiral is visible.Explain the specific visual difference briefly.If neither candidate has stronger evidence, answer tie.If the evidence is inadequate, answer uncertain.Do not favor brightness, central position, orvisual complexity unless it directly supports thespecified morphology.Return only:winner, evidence_type, evidence, visibility.
```

## 26. Prompt D：错误知识条件

保持文本数量、长度与输入预算尽可能相近。

用不相关或随机匹配的文本组替换真实形态判据。

目的：

判断性能变化是否确实依赖科学知识的正确对应。

## 27. Prompt E：直接目标比较

不提供科学文本，也不要求详细证据。

只问哪个候选更可能与目标相关。

该方案是重要基线。

如果这个简单提示与复杂知识约束同样有效，不能宣称科学知识有独立贡献。

## 28. 顺序一致性

对于开发集中的一部分候选对，运行：

[  
F(A,B)  
]

以及：

[  
F(B,A)  
]

将输出重新映射为同一物理候选的胜负后比较。

记录：

- 完全一致率；

- 胜负反转率；

- Tie 率；

- Uncertain 率；

- 证据类型一致率。

对顺序不稳定的比较：

- 可以降低权重；

- 可以弃权；

- 不能直接取模型自报置信度并当作概率。

如 GPU 预算允许，可以对正式测试折使用预先冻结的双顺序协议，但不能根据测试 IoU 挑选正确的一次回答。

---

# Part VIII：48GB GPU 下的教师实验预算

## 29. 第一轮 Probe

建议先在训练/开发数据中抽取：

- 30 张正图；

- 30 张负图；

- 每图约 10 个候选；

- 每图约 12–15 条比较边。

比较三个主要 Prompt：

- 普通视觉；

- 形态证据约束；

- 科学知识条件。

并抽取一部分候选对进行顺序交换。

这一阶段不是最终测试。

## 30. 第二轮全量比较

在第一轮证明存在有效判断信号后，对全部外层折执行固定协议。

主配置：

```
pairwise:  top_n: 10  edges_per_image: 18  teacher_modes:    - neutral    - evidence    - knowledge
```

354 张图、每图 18 条边，对单种 Prompt 约为：

[  
354\times18=6372  
]

次比较。

三种 Prompt 约为：

[  
19116  
]

次比较。

这是规划调用量，不是已经测得的运行次数或时长。

实际还要考虑：

- JSON 重试；

- 顺序交换；

- 失败恢复；

- 运行中断；

- 上下文输入增加；

- 额外消融。

必须先完成实际吞吐压测，再决定全量运行方式。

## 31. 缓存机制

每个比较记录必须包含：

```
image_idfold_idproposal_A_idproposal_B_idbox_Abox_Bcomparison_taskprompt_versionscientific_text_idsinput_ordermodel_revisionprocessor_revisiongeneration_parametersraw_responseparsed_responseparse_successlatencygpu_memory_peak
```

缓存 Key 必须由全部实际输入条件决定。

A/B 交换顺序应被视为不同的推理输入，但应能映射到同一无向候选对。

---

# Part IX：教师能力的独立诊断

## 32. 必须分开衡量两种能力

### Morphology Preference

比较结论是否有真实可见形态证据。

只能在具有独立人工或可信视觉复核的子集上报告准确率。

不得把原有 Codex 弱标签直接称为专家真值。

### Localization Preference

对于训练/开发正图：

4B 选择的候选是否具有更高 IoU？

统计：

- IoU preference accuracy；

- Tie rate；

- Uncertain rate；

- 明确 IoU 差距子集准确率；

- D8 分数相近的困难对子集准确率；

- 空间分离对子集准确率；

- 高重叠尺度对子集准确率。

允许出现：

形态判断合理，但 IoU 偏好不正确。

这说明形态比较不一定等价于框定位。

## 33. 需要重点识别的失败

- 偏爱更亮的区域；

- 偏爱更复杂的弧线；

- 偏爱中心区域；

- 将普通弯折误判为 Hook；

- 将交叉弧误判为卷绕；

- 在没有足够证据时仍强行二选一；

- A/B 交换顺序后结果改变；

- 科学文本诱导错误形态判断；

- 选中形态更明显但 IoU 更低的框。

## 34. 第一阶段成功条件

只有当 4B 在困难候选对中表现出高于随机选择、且优于 D8 伪偏好的互补判断能力时，才进入大规模图排序。

不能仅靠所有候选对上的平均准确率判断。

因为大量容易区分的候选对可能掩盖真正的困难排序问题。

---

# Part X：稀疏偏好图排序

## 35. 偏好图

图节点：

[  
V={1,\ldots,N}  
]

边：

[  
E={(i,j)}  
]

对每条边记录：

[  
y_{ij}  
]

其取值包括：

- i wins；

- j wins；

- tie；

- uncertain。

还应记录：

- Prompt 类型；

- 科学文本组；

- 比较任务；

- 顺序一致性；

- 证据类型。

## 36. 基线 G0：胜场排序

最简单的方法：

\sum_{j:(i,j)\in E}  
w_{ij}  
\mathbf1(i\succ j)  
]

但不同节点度数可能不同，因此需要归一化或采用公平的比较图。

不得让比较次数更多的候选天然得高分。

## 37. 基线 G1：Bradley–Terry 排序

定义：

\sigma(\theta_i-\theta_j)  
]

对于明确胜负边，最小化：

-\sum_{(i,j)\in E_{\mathrm{decisive}}}  
w_{ij}  
\log P(y_{ij}\mid\theta_i,\theta_j)  
]

不能把 uncertain 当作确定胜负。

Tie 可以：

- 不产生强胜负边；

- 或使用明确的带平局概率模型。

两种处理必须分开报告。

## 38. 方法 G2：D8 先验正则图排序

这是建议的主要排序形式。

\arg\min_\theta  
\left[  
\mathcal L_{BT}(\theta)  
+  
\frac{\mu}{2}  
|\theta-\tilde s^{D8}|_2^2  
\right]  
}  
]

其中：

[  
\tilde s^{D8}  
]

是仅通过训练折确定方式校准后的原始分数。

对 (\mu>0) 且边损失为凸 Logistic 损失的情况，该目标具有强凸二次正则项，因此存在唯一最优解。

这一性质可以作为稳定性分析的基础。

需要注意：

- D8 分数的校准不能使用测试真值；

- (\mu) 必须通过内部验证选择；

- 强凸性不意味着排序一定更准确。

## 39. 方法 G3：不确定性加权图

对于顺序稳定、证据充分的比较：

[  
w_{ij}  
]

可设置较高权重。

对于：

- Uncertain；

- 交换顺序不一致；

- 证据不充分；

- 可见性差；

降低权重或弃权。

第一版使用固定规则。

第二版才考虑学习权重。

必须与：

- 全边等权；

- 随机边权；

- 只保留高质量边；

- 只保留 D8 高分边；

比较。

## 40. 偏好图重要对照

必须比较：

- D8 原始排序；

- 随机胜负图；

- D8 生成的伪偏好图；

- 4B 普通视觉偏好图；

- 4B 证据约束偏好图；

- 4B 科学知识条件偏好图；

- 4B 错误知识偏好图；

- 胜场排序；

- BT 排序；

- BT + D8 先验；

- BT + D8 + 不确定性加权。

图结构和边数必须尽量保持一致。

---

# Part XI：主动比较与预算效率

## 41. 为什么需要主动选择比较边？

不是所有候选对都同样有价值。

如果 D8 已经将候选 A 明显排在 B 前面，且两者分数差很大，再调用 4B 比较可能不能带来很多信息。

更值得比较的是：

- D8 无法区分的困难对；

- 排序靠前且空间互不重叠的候选；

- 具有竞争关系的相似尺度框。

## 42. 主动比较策略

初始图先构建连通骨架。

随后根据：

[  
u_{ij}  
]

选择额外比较边。

可以考虑：

\operatorname{Uncertainty}*{ij}  
\times  
\operatorname{RankingImpact}*{ij}  
]

其中：

- Uncertainty：当前排序对两候选的相对偏好不确定性；

- RankingImpact：该边如果发生反转，是否可能改变 Top-5。

不建议一开始训练复杂的主动策略网络。

先采用规则形式。

## 43. 预算对照

每图比较边数：

[  
E\in{9,15,20,30,45}  
]

对于 Top-10：

- 9 条是连通树的最小边数；

- 45 条是全部两两比较。

研究：

- 排序性能；

- Uncertain 比例；

- 调用成本；

- 性能饱和点。

如果 15 条边已经接近 45 条边效果，那么稀疏偏好图才有实际意义。

---

# Part XII：科学文本独立贡献实验

## 44. 最重要的消融

必须比较：

### K0：无科学文本

4B 只根据普通视觉提示比较。

### K1：通用形态指导

只给 Hook、Curl、Bending 等一般术语。

### K2：真实 112 文本中的相关科学判据

使用原始文本 ID 所支持的判据。

### K3：随机科学文本

控制数量和尽量相近的长度。

### K4：错误或不相关形态判据

检验文本误导。

### K5：不经过 4B，直接使用 Qwen Embedding 的科学文本查询

检验 4B 的额外作用。

## 45. 需要回答

如果：

[  
K2>K0  
]

说明科学判据可能有增量价值。

但仍必须要求：

[  
K2>K3  
]

以及：

[  
K2>K1  
]

否则收益可能来自增加提示词长度、通用视觉指令或语言先验，而不是原有科学知识库的独立信息。

所有差异必须使用相同候选、相同比较边与相近推理预算。

## 46. 生成证据与 Embedding-2B 的结合

4B 输出简短 Evidence 后，可以使用 Embedding-2B 编码：

[  
e_{ij}=E_T(\text{evidence}_{ij})  
]

再与科学文本进行匹配。

但这属于辅助模块。

不能将：

“4B 阅读某条科学文本后生成的 Evidence 与同条文本相似”

作为独立验证。

必须设置无科学文本生成证据的控制条件。

建议先使用 Evidence Embedding 进行：

- 证据聚类；

- 形态错误分析；

- 文本对应关系审计。

只有证明它能改善真实排序后，才加入评分函数。

---

# Part XIII：轻量偏好蒸馏

本阶段仅在教师偏好具有明确定位收益后开展。

## 47. 学生模型目标

希望训练后不必每张图都调用 4B 完成所有比较。

学生输入：

[  
v_i,v_j  
]

其中视觉特征来自冻结 Embedding-2B。

同时输入：

- 候选几何；

- D8 分数；

- 候选间相对位置；

- 候选尺度；

- 可选科学文本 Embedding。

输出：

[  
\hat p_{ij}  
]

表示学生对候选相对偏好的估计。

## 48. 推荐学生架构

使用对称的共享候选编码器：

[  
h_i=f_\theta(v_i,g_i)  
]

[  
s_i=w^\top h_i  
]

预测：

\sigma(s_i-s_j)  
}  
]

这样天然满足：

[  
\hat p_{ij}=1-\hat p_{ji}  
]

对明确胜负输出，避免因输入顺序导致不合理的非反对称预测。

如加入成对交互项，必须保证交换候选时的数学反对称性。

## 49. 科学文本条件学生

后续可以实现：

f_\theta(v_i,g_i,E_T(T_k))  
]

其中：

[  
T_k  
]

来自现有科学文本组。

这样学生模型不仅能学习固定类别排序，还能够响应不同形态判据。

必须比较：

- 真实科学文本；

- 随机文本；

- 非语言查询向量；

- 固定类别原型。

如果学生对不同文本输入反应完全相同，不能宣称具有文本条件定位能力。

## 50. 蒸馏损失

建议分三部分：

[  
\boxed{  
\mathcal L=  
\lambda_t\mathcal L_{\mathrm{teacher}}  
+  
\lambda_g\mathcal L_{\mathrm{GT}}  
+  
\lambda_r\mathcal L_{\mathrm{reg}}  
}  
]

其中：

### Teacher Loss

让学生模仿 4B 的高可靠偏好。

### Ground-Truth Ranking Loss

利用训练折人工框的 IoU 排序信号。

### Regularization

限制参数量与过拟合。

对于 4B 的 Uncertain 比较，不应强制学生学习一个确定方向。

## 51. 避免标签泄漏

最重要的规则：

**学生模型只能使用外层训练折产生的 4B 教师判断和人工框排序监督。**

不能使用测试折的教师判断训练学生后，再在同一测试折宣称独立泛化性能。

允许在测试折推理阶段运行冻结 4B 进行在线偏好排序，但必须将其作为明确的 Teacher-Online 方法，与 Student-Only 方法分开报告。

## 52. 学生实验对照

至少包括：

- S0：D8；

- S1：仅人工框排序监督；

- S2：仅 4B 蒸馏；

- S3：人工框 + 4B 蒸馏；

- S4：人工框 + 随机偏好教师；

- S5：人工框 + D8 伪教师；

- S6：科学文本条件学生；

- S7：非语言参数匹配学生。

只有 S3 或 S6 优于 S1、S5、S7，才有理由认为 4B 及科学文本提供了额外监督价值。

---

# Part XIV：评价指标

## 53. 主指标

必须沿用固定协议计算：

- Recall@5 IoU≥0.5；

- Mean Best IoU@5；

- 图像级 FPR。

辅助指标：

- Recall@1 IoU≥0.5；

- Recall@5 IoU≥0.3；

- Recall@5 IoU≥0.75；

- Top-K Oracle Coverage；

- 正确候选平均排名；

- Reciprocal Rank；

- 负图最大目标分数。

## 54. 特别处理 Top-5 与 NMS

对于固定 Top-5 候选池：

如果输出全部五个候选且不删除任何框，仅改变它们的顺序，Recall@5 不应改变。

因此必须分别评价：

1. NMS 前的候选排名；

2. NMS 前 Top-1；

3. NMS 前固定候选池 Best IoU；

4. NMS 后 Top-5；

5. 完整候选池上的最终 Top-5。

这样才能区分：

- 真正排序改善；

- NMS 依赖顺序造成的变化；

- 候选池覆盖不足。

绝不允许只报告 NMS 后 Recall@5，便将提升全部归因于成对形态理解。

## 55. 负图评价

正负图像必须采用完全一致的：

- 候选预算；

- 比较边数；

- Prompt 类型；

- 图排序；

- 评分融合；

- 拒检阈值选择方法。

不能像 HVRG 上一轮那样，正图生成多种描述、负图仅生成一种描述，然后直接比较完整系统 FPR。

在图像级拒检中，需要保持可比较的全局分数校准，尤其注意 BT 分数存在平移不识别性。

D8 先验约束可以提供分数锚点，但最终拒检阈值仍必须由内部验证确定。

---

# Part XV：统计检验

## 56. 完整五折

正式模型采用：

- 固定外层五折；

- 至少三种训练随机种子；

- 内层验证选择超参数；

- 相同测试图像上的逐图配对比较。

4B 确定性推理不必人为重复三次完全相同的调用。

三随机种子主要用于可学习的图融合参数、学生模型与存在随机性的训练过程。

## 57. 统计方法

按照事件或可靠日期组进行 Cluster Bootstrap。

报告：

- 均值；

- 逐折结果；

- 逐种子结果；

- 配对差异；

- 95% 置信区间；

- 新修复案例；

- 新错误案例。

不要把大量候选对当作互相独立的图像样本。

如果比较多个 Prompt 和多个模型，需要明确主要对照与探索性比较，并说明多重比较问题。

---

# Part XVI：理论分析任务

## 58. 命题一：偏好排序的可识别性

Bradley–Terry 模型中：

[  
P(i\succ j)=\sigma(\theta_i-\theta_j)  
]

若：

[  
\theta_i'=\theta_i+c  
]

则比较概率不变。

所以纯 BT 分数具有全局平移不识别性。

必须通过：

- 固定均值；

- 固定锚点；

- 或 D8 先验；

解决识别和跨图分数校准问题。

## 59. 命题二：强凸先验下的稳定性

考虑：

[  
F(\theta)=  
\mathcal L_{BT}(\theta)  
+  
\frac{\mu}{2}  
|\theta-s_0|_2^2  
]

在：

[  
\mu>0  
]

的条件下，如果 BT 部分是凸损失，那么目标函数强凸。

可以进一步研究：

当比较边的标签或权重发生小幅扰动时，最优分数变化能否获得稳定性上界。

必须陈述完整假设，例如：

- 梯度扰动有界；

- 正则系数为正；

- 比较边权有界。

禁止直接宣称方法对任意 LLM 幻觉具有理论鲁棒性。

## 60. 命题三：弃权的决策意义

如果视觉证据不足，强制比较可能引入错误边。

设计显式的：

[  
\text{uncertain}  
]

或：

[  
\text{tie}  
]

有机会降低错误偏好的传播。

但弃权也会减少图的有效边数。

因此应研究：

- 错误率随弃权比例的变化；

- 图连通性；

- Top-K 排序性能；

- 比较预算。

不要仅报告弃权后剩余样本的高准确率，而忽略覆盖率下降。

## 61. 命题四：知识条件的实际作用

研究：

[  
P(i\succ j\mid I_i,I_j,T_k)  
]

相较：

[  
P(i\succ j\mid I_i,I_j)  
]

是否存在有用差异。

由于科学文本可能影响模型注意力及语言先验，因此必须通过正确文本、错误文本和普通形态提示进行对照。

不能仅以两个分布不同，便宣称科学知识带来正确的视觉理解。

---

# Part XVII：机制分析与图表

## 62. 必须生成的图

### Figure 1：ECPR 完整架构

包含：

- ASI 图像；

- Qwen Embedding-2B 粗排序；

- 稀疏候选比较图；

- 4B-Instruct 证据约束判断；

- 科学文本判据；

- 不确定性偏好图；

- BT + D8 排序；

- 可选学生蒸馏。

### Figure 2：候选图示例

在真实 ASI 图像上展示 Top-10 候选与实际比较边。

### Figure 3：候选覆盖率

Top-5、10、20、40 Oracle。

### Figure 4：教师比较可靠性

包括 A/B 顺序交换、Tie 和 Uncertain。

### Figure 5：知识条件消融

无文本、普通形态术语、真实科学文本、随机科学文本。

### Figure 6：排序方法消融

胜场、BT、BT+D8、可靠性加权 BT。

### Figure 7：比较边预算

每图 9、15、20、30、45 条边的性能—成本曲线。

### Figure 8：教师和学生定位表现

D8、Teacher-Online、Student-Only、Student+Teacher。

### Figure 9：典型成功案例

展示原来 D8 排错、4B 比较后修复的候选。

### Figure 10：失败案例

包括：

- 4B 偏爱亮弧；

- 科学文本诱导幻觉；

- 形态偏好与 IoU 偏好不一致；

- 顺序交换不稳定；

- 有效候选不在 Top-10；

- 高度重叠候选难以区分。

---

# Part XVIII：工程测试与安全检查

## 63. 强制单元测试

至少实现：

1. GPU 与模型正常加载。

2. BF16 和 Processor 正确。

3. 双图输入顺序正确。

4. A/B 交换后物理候选 ID 映射正确。

5. 原始框坐标不变。

6. 同一图所有候选属于同一折。

7. 候选选择不读取测试人工框。

8. Prompt 不读取测试类别标签。

9. 真实科学文本 ID 对应正确。

10. JSON 输出完整解析。

11. 截断输出不得静默通过。

12. Tie 和 Uncertain 能正确处理。

13. 比较图保持连通。

14. BT 优化能够收敛。

15. 正则参数有效。

16. 拒检分数可校准。

17. 固定候选池的无 NMS R@5 不会因纯重排而变化。

18. 强基线评分没有被错误覆盖。

19. 负图和正图比较协议相同。

20. 学生模型无法访问测试折教师标签。

21. 学生反对称偏好性质正确。

22. 冻结 Embedding 主干不会更新。

23. 训练参数梯度有效。

24. 所有模型输出都有缓存与日志。

25. 中断可恢复。

26. 相同输入和配置可复现。

27. 统计分析基于实际保存预测。

28. 无测试集超参数选择。

---

# Part XIX：分阶段执行顺序

## Phase 0：环境和基线

完成：

- 48GB GPU 测试；

- 模型安装；

- BF16 推理；

- 数据迁移审计；

- D8 统一复现；

- 候选 Top-N Oracle。

输出环境报告。

## Phase 1：候选对数据集

构建：

- 随机对；

- D8 困难对；

- 空间分离对；

- 重叠尺度对；

- 混合稀疏图。

完成无泄漏检查。

## Phase 2：4B 成对判断 Probe

实现：

- 普通视觉比较；

- 形态证据比较；

- 科学知识比较；

- 错误知识比较；

- A/B 顺序交换。

计算：

- IoU 偏好准确率；

- 弃权率；

- 顺序一致率；

- 困难对纠错率；

- 推理成本。

## Phase 3：偏好图排序

实现：

- 胜场；

- BT；

- BT+D8；

- 不确定性加权 BT。

在内部验证中检验是否优于 D8。

## Phase 4：知识贡献

比较真实科学判据与随机、错误及通用判据。

分析科学知识是否产生增量。

## Phase 5：比较预算

研究 Top-10、20、40 与不同边数。

先优化性价比，再扩大规模。

## Phase 6：学生蒸馏

只有教师图排序通过内部验证后执行。

训练轻量排序器，与人工框监督和 D8 伪教师比较。

## Phase 7：正式五折

对已经选择的方法完成五折和多种子评价。

计算配对置信区间和错误修复。

## Phase 8：理论与机制分析

验证：

- 图排序稳定性；

- 知识条件贡献；

- 错误偏好传播；

- 弃权与覆盖率权衡；

- 学生蒸馏增益。

---

# Part XX：必须设置的停止条件

## Gate 0

如果模型加载、数据迁移或 D8 基线复现异常，先修复，不进入正式实验。

## Gate 1

如果 4B 成对判断在困难候选对中没有超出 D8 的互补价值，不开展昂贵的全量图排序。

## Gate 2

如果真实科学文本判据不优于通用提示和随机文本，不将科学知识模块视为主要创新。

可以继续研究纯视觉证据比较，但必须调整论文定位。

## Gate 3

如果 BT+D8 没有优于 D8，先检查偏好标签与 IoU 目标是否一致。

不要通过反复增加图网络层数强行提高指标。

## Gate 4

如果蒸馏学生不优于同参数的人工框监督学生，不把蒸馏作为独立贡献。

## Gate 5

只有在正式五折、可靠统计以及真实文本反事实对照中成立的收益，才允许进入最终论文贡献声明。

---

# Part XXI：预期交付

最终至少生成：

```
reports/  phase0_environment.md  data_migration_audit.md  baseline_reproduction.md  candidate_oracle.md  pair_dataset_audit.md  teacher_pairwise_probe.md  order_bias_analysis.md  morphology_preference_analysis.md  localization_preference_analysis.md  knowledge_conditioning.md  graph_ranking_results.md  uncertainty_ablation.md  compute_budget_analysis.md  student_distillation.md  fivefold_results.md  statistical_analysis.md  mechanism_analysis.md  failure_case_analysis.md  FINAL_RESEARCH_CONCLUSIONS_中文.md
```

同时保存：

- 所有配置；

- 运行环境；

- 源代码；

- 原始模型生成结果；

- 完整 JSON；

- 候选坐标；

- 比较图边；

- 偏好标签；

- 证据描述；

- 科学文本 ID；

- D8 原始评分；

- BT 排序结果；

- 学生预测；

- 每张图最终 Top-K；

- 所有随机种子；

- Checkpoint；

- 显存与时间日志；

- 配对统计原始数据；

- 成功与失败可视化。

不得虚构结果，不得只提供最终均值。

---

# Part XXII：最终科研结论必须回答

1. 4B-Instruct 是否能够可靠比较两个 ASI 候选的可见形态？

2. 成对比较是否优于独立自由文本 Caption？

3. 科学文本判据是否带来额外判断能力？

4. 4B 是否存在显著 A/B 位置偏好？

5. 允许 Tie/Uncertain 是否改善有效判断质量？

6. 形态偏好与人工框 IoU 偏好之间有多大差异？

7. 稀疏偏好图是否真的改善候选排序？

8. BT+D8 是否优于纯 BT 和 D8？

9. 多少条比较边最有效？

10. Top-10 与 Top-20/40 是否值得增加计算成本？

11. 正负图像的误检率是否在相同协议下改善？

12. 4B 教师的有效判断是否可以被 Embedding-2B 学生学习？

13. 纯视觉学生与科学文本条件学生谁更好？

14. 增益是否在五折、多种子中稳定存在？

15. 数学稳定性分析是否与实际错误边实验一致？

16. 该方法是否真正具有独立于已有成对排序技术的创新贡献？

17. 是否具有足够的实验与理论证据支撑高水平 SCI 方法论文？

---

# Part XXIII：立即开始执行

请按以下顺序工作：

**第一批执行：**

1. 在 48GB 云服务器部署两个 Qwen 模型。

2. 审计数据迁移与 D8 基线。

3. 重新计算 Top-N Oracle。

4. 构建 Top-10 稀疏候选比较图。

5. 执行 4B 成对形态判断 Probe。

6. 验证 A/B 顺序一致性、IoU 偏好和科学文本作用。

**第二批执行：**

7. 在 Probe 通过后执行图排序。

8. 比较 D8、BT、BT+D8 以及不确定性加权模型。

9. 进行真实科学文本与随机文本对照。

**第三批执行：**

10. 在定位增益得到验证后开展学生蒸馏。

11. 进行 Top-20/40 与边数扩展。

12. 执行正式五折和统计分析。

必须遵循阶段门控。不能因为 GPU 资源增加就跳过机制验证、直接运行大规模复杂模型。

本项目最终必须验证：

**Qwen3-VL-4B-Instruct 在科学形态知识约束下生成的成对视觉偏好，能否通过稳定的稀疏图排序，提供冻结视觉 Embedding 和非语言类别原型无法获得的额外空间定位能力。**
