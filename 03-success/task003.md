# AuroraAlign-HVRG 完整科研实验任务书

## 0. 任务定位与总体要求

你是一名具备计算机视觉、视觉语言模型、目标定位、小样本学习、统计实验设计和科研代码审计经验的高级 Research Engineer。

请基于现有 AuroraAlign 系列研究，创建一个新的独立项目：

**AuroraAlign-HVRG: Hierarchical Visual Reasoning-Guided Grounding for Auroral Vortex Localization**

中文名称：

**面向极光涡旋定位的层次化视觉推理引导方法**

本项目必须真正编写代码、运行实验、分析数据并产出可复现的科研报告，而不能仅停留在架构讨论或理论推演。

### 核心任务

利用冻结的 Qwen3-VL-4B-Instruct 对同一张 ASI 图像生成：

1. 整图级结构描述；

2. Patch 独立形态描述；

3. Patch + 周围上下文的形态描述；

4. 在整图结构提示下的 Patch 形态描述。

随后使用冻结的 Qwen3-VL-Embedding-2B 编码：

- 原始 ASI 候选区域；

- 上述生成描述；

- 现有 112 条科学描述文本。

设计并检验一种具有可靠性约束的层次化视觉语言定位框架，通过融合视觉证据与生成语义，对极光涡旋候选框进行重新排序。

### 核心研究问题

**Research Question 1**

整图结构信息能否提高局部 Hook、Curl、Fold、Arc Bending 等形态描述的准确性？

**Research Question 2**

由 4B-Instruct 生成的局部形态描述，是否能够改善候选区域排序？

**Research Question 3**

将生成描述映射到原有科学文本语义空间后，是否存在超越普通视觉类别原型的独立增益？

**Research Question 4**

当全局结构先验与局部视觉证据不一致时，可靠性建模能否减少生成描述导致的错误定位？

**Research Question 5**

在严格控制候选数量、推理成本、监督强度和模型容量的前提下，该方法是否仍具有实际价值？

### 项目成功标准

不能仅因为生成的文本流畅、视觉语言相似度提高或描述长度增加，就认定实验成功。

只有在以下方面取得可信证据，才考虑将 HVRG 发展为正式论文方法：

- 区域定位指标改善；

- 真实生成描述优于打乱描述和通用描述；

- 全局条件描述相较纯 Patch 描述存在可归因的增益；

- 相同候选预算下优于强视觉基线；

- 生成文本与实际图像内容具有合理对应；

- 结果不是通过测试集选参得到；

- 参数量、推理次数和计算成本有明确记录。

---

# 1. 现有研究背景

## 1.1 数据情况

已有数据大致包括：

- 150 张正类 ASI 图像，每张有一个人工目标框；

- 204 张图像级负类 ASI 图像；

- ASI 图像尺寸约 440×440；

- 112 条现有科学文本描述；

- 已经生成的多尺度候选区域；

- 既有五折交叉验证；

- 现有 Codex 形态审计资料。

需要特别注意：

已有正图可能包含其他未标注的相似结构，单个人工框不等于图中所有潜在涡旋实例均已标注。

旧实验中的部分正样本存在目录间重复，必须按照实际图像身份进行去重与跨折审计。

不要以此处数量直接替代数据清单，必须读取真实 Manifest 核实。

## 1.2 此前实验结论

CSDM 和 CDG 系列实验提示：

1. Qwen 图文特征中存在明显的公共方向。

2. 简单删除公共方向可能显著损害定位。

3. 提高文本区分度，不一定提高 IoU。

4. 固定文本差分和候选相关视觉差分没有提供稳定定位收益。

5. 非语言类别原型是很强的对照。

6. 正确候选常已存在，但没有进入模型 Top-5。

7. 原有科学文本和实际图像中可见的局部形态之间可能存在表达粒度不一致。

最近 CDG 的候选 Oracle 报告指出：

- 150 张正图中，132 张存在至少一个 IoU≥0.5 的候选框；

- 全候选 Oracle 覆盖率约为 88%；

- 强基线仍存在大量正确候选未进入 Top-5 的情况。

Agent 必须从原始报告、预测文件和当前代码重新确认这些数字及其统计口径。

**本研究优先解决候选排序，不以立即训练大规模 XYWH 检测头为目标。**

---

# 2. 项目路径与文件隔离

## 2.1 只读来源项目

```
D:\success\AuroraAlignD:\success\AuroraAlign-MSPD:\success\AuroraAlign-CSDMD:\success\AuroraAlign-CDG
```

Codex 原生视觉审计：

```
D:\success\AuroraAlign\results\codex_native_vision_20261113
```

## 2.2 新项目根目录

```
D:\success\AuroraAlign-HVRG
```

禁止覆盖旧实验的：

- 原始图像；

- 人工框；

- 数据划分；

- 文本库；

- 预训练模型；

- Checkpoint；

- 预测文件；

- 报告。

允许复用已经通过审计的只读 Embedding 缓存。

## 2.3 建议目录

```
AuroraAlign-HVRG/│├── configs/│   ├── paths.yaml│   ├── data.yaml│   ├── qwen_instruct.yaml│   ├── qwen_embedding.yaml│   ├── proposal_selection.yaml│   ├── caption_protocol.yaml│   ├── fusion.yaml│   └── evaluation.yaml│├── data/│   ├── manifests/│   ├── splits/│   ├── proposal_lists/│   ├── global_captions/│   ├── patch_captions/│   ├── caption_embeddings/│   ├── image_embeddings/│   └── text_knowledge_base/│├── src/│   ├── models/│   │   ├── instruct_wrapper.py│   │   ├── embedding_wrapper.py│   │   ├── caption_encoder.py│   │   ├── hierarchical_fusion.py│   │   └── reliability_gate.py│   ││   ├── prompting/│   │   ├── global_prompt.py│   │   ├── patch_prompt.py│   │   ├── context_prompt.py│   │   └── hierarchical_prompt.py│   ││   ├── proposals/│   │   ├── selection.py│   │   ├── spatial_diversity.py│   │   └── candidate_oracle.py│   ││   ├── generation/│   │   ├── generate_global.py│   │   ├── generate_patch.py│   │   ├── generate_context.py│   │   └── validate_caption.py│   ││   ├── evaluation/│   ├── visualization/│   ├── statistics/│   └── utils/│├── experiments/│   ├── phase0_audit.py│   ├── phase1_candidate_coverage.py│   ├── phase2_global_caption.py│   ├── phase3_patch_caption.py│   ├── phase4_caption_quality.py│   ├── phase5_embedding_alignment.py│   ├── phase6_frozen_reranking.py│   ├── phase7_reliability_fusion.py│   └── phase8_full_cv.py│├── tests/├── checkpoints/├── predictions/├── figures/├── logs/├── results/├── reports/└── README.md
```

必须提供统一运行入口及依赖清单。

---

# 3. 两个基础模型的职责

## 3.1 Qwen3-VL-4B-Instruct

角色：

**冻结的视觉观察与形态描述生成器。**

输入可以包括：

- 原始完整 ASI 图像；

- 单个候选 Patch；

- 候选周围更大范围的上下文；

- 当前候选在整图中的位置标记；

- 第一阶段生成的整图结构描述。

输出：

- 可见形态；

- 曲率和折返结构；

- 连续性；

- 结构完整程度；

- 上下文关系；

- 可见性及不确定信息；

- 简洁自然语言描述。

不要求其直接输出二分类标签。

不允许将其生成的 Vortex、Spiral、Cyclone 等名称自动当作已证实的真实结构。

## 3.2 Qwen3-VL-Embedding-2B

角色：

**冻结的跨模态表示编码器。**

负责提取：

[  
v_i=E_I(P_i)  
]

[  
e_i=E_T(C_i)  
]

[  
t_j=E_T(T_j)  
]

其中：

- (P_i)：候选 Patch；

- (C_i)：Instruct 生成的候选描述；

- (T_j)：原有科学文本。

使用与模型官方实现一致的输入处理协议。

必须记录：

- 模型完整版本；

- 权重修订版本；

- Processor 版本；

- 提取 Embedding 的方式；

- 文本指令或检索任务模板；

- 归一化位置；

- 输入图像缩放方式；

- 精度；

- 批处理设置。

不要直接假设不同文本输入模板得到的 Embedding 可比较。

---

# 4. 核心网络架构

定义完整 ASI 图像：

[  
I  
]

候选框集合：

[  
B={b_1,\ldots,b_N}  
]

每个候选对应图像区域：

[  
P_i=\operatorname{Crop}(I,b_i)  
]

扩展上下文：

\operatorname{ExpandCrop}(I,b_i,\rho)  
]

初始：

[  
\rho\in{1.5,2.0}  
]

具体选取应通过内部验证决定。

### 4.1 全局视觉理解

[  
C_G=F_{\mathrm{4B}}(I,p_G)  
]

其中 (p_G) 是固定全局提示词。

### 4.2 Patch 独立理解

[  
C_i^L=  
F_{\mathrm{4B}}(P_i,p_L)  
]

只输入 Patch。

### 4.3 Patch 上下文理解

[  
C_i^C=  
F_{\mathrm{4B}}(P_i,P_i^{ctx},p_C)  
]

输入 Patch 及上下文视觉证据，不提供全局生成文本。

### 4.4 全局条件 Patch 理解

[  
C_i^H=  
F_{\mathrm{4B}}  
(I,P_i,P_i^{ctx},C_G,p_H)  
]

或在符合资源预算的条件下，将完整图像的可见信息和全局描述共同提供。

必须清晰区分：

- 仅增加上下文图像；

- 增加整图图像；

- 增加整图生成描述。

三者不是同一种处理。

### 4.5 文本 Embedding

[  
e_G=E_T(C_G)  
]

[  
e_i^L=E_T(C_i^L)  
]

[  
e_i^C=E_T(C_i^C)  
]

[  
e_i^H=E_T(C_i^H)  
]

现有科学文本：

[  
t_j=E_T(T_j)  
]

### 4.6 基础视觉评分

[  
s_i^{base}  
]

沿用已经审计的强基线，例如 D8 非语言类别原型。

不得因加入 4B 而删除强基线。

### 4.7 局部文本相容性

\operatorname{Agg}_{j\in\mathcal T^+}  
\cos(e_i^L,t_j)  
]

### 4.8 上下文文本相容性

\operatorname{Agg}_{j\in\mathcal T^+}  
\cos(e_i^C,t_j)  
]

### 4.9 全局条件文本相容性

\operatorname{Agg}_{j\in\mathcal T^+}  
\cos(e_i^H,t_j)  
]

注意：所有科学文本不能默认属于同一正类。

应从现有知识库的真实结构中识别可靠的正类、负类和中性描述，并保存 ID。

不能在测试集上选择效果最好的文本。

---

# 5. Phase 0：基础代码与数据审计

## 5.1 必做事项

检查原始项目真实的数据路径和文件结构。

核实：

1. 150 张正图是否全部存在；

2. 204 张负图是否全部存在；

3. 人工框坐标格式；

4. 不同正图目录间重复情况；

5. 现有 112 条文本的真实内容和类别；

6. Embedding 缓存是否匹配当前模型；

7. 现有候选数量与生成方法；

8. 五折划分方法；

9. 强基线 Checkpoint；

10. 现有图像级拒检阈值；

11. 负类图像的评分和误检定义；

12. Qwen3-VL-4B-Instruct 是否可正常加载；

13. GPU 显存及运行环境；

14. 现有代码中有无训练参数未更新的缺陷。

必须单独核查过去出现的自然日跨折问题。

如果旧项目使用事件级分组而非自然日分组，给出具体样本及理由。

## 5.2 统一文件身份

所有图片使用稳定 ID。

同一原始图像的：

- 多个文件副本；

- 多个候选；

- 多个上下文裁剪；

- 多个描述版本；

必须绑定相同原图 ID 和折 ID。

测试折不得参与提示词挑选、候选预算选择、融合超参数选择或门控训练。

## 5.3 输出

```
reports/phase0_data_audit.mdreports/model_environment_audit.mdreports/baseline_reproduction.mddata/manifests/all_images.csvdata/splits/fixed_splits.csv
```

---

# 6. Phase 1：候选生成与候选覆盖率

本阶段优先级非常高。

因为 4B 只能重新排序已经送给它观察的候选。

## 6.1 完整候选 Oracle

对所有正图计算：

\max_{i=1,\ldots,N}  
\operatorname{IoU}(b_i,b_{\mathrm{gt}})  
]

报告：

- 全候选 IoU≥0.5 覆盖率；

- 全候选 IoU≥0.75 覆盖率；

- 平均最佳 IoU；

- 每张图的最佳候选索引。

## 6.2 D8 Top-N Oracle

分别选择：

[  
N\in{5,10,20,30,40,60}  
]

计算：

[  
O_N=  
\max_{i\in\operatorname{TopN}(D8)}  
\operatorname{IoU}(b_i,b_{\mathrm{gt}})  
]

再分别统计 IoU≥0.5 的覆盖率。

重点回答：

如果只允许 4B 描述 20 或 40 个 Patch，理论上最多能恢复多少原来排序失败的图像？

## 6.3 空间多样化候选

实现候选选择策略：

### S0：纯 D8 Top-N

### S1：D8 Top-N + NMS 去重

### S2：D8 高分候选 + 空间多样化候选

### S3：D8 高分候选 + 多尺度探索候选

### S4：按固定空间尺度分层抽样

必须保证各策略具有相同总候选预算。

候选选择不能利用测试人工框。

## 6.4 正式策略确定

根据训练折内部验证，选择一个固定策略。

正式测试中不能为了提高 Oracle 临时增加目标附近候选。

## 6.5 输出

```
reports/candidate_oracle_analysis.mdresults/topN_oracle.csvresults/proposal_selection_ablation.csvfigures/candidate_coverage/
```

### Gate 1

如果 Top-20 Oracle 较低，不允许直接进入只描述 Top-20 的方案。

应选择覆盖更好的候选预算，或者明确报告整个系统受到候选筛选上限限制。

---

# 7. Phase 2：全局视觉理解生成

## 7.1 全局理解目标

Qwen3-VL-4B-Instruct 应描述：

- 主要极光结构；

- 极光弧连续性；

- 全局走向；

- 局部明显弯折；

- 是否存在交叉；

- 是否存在弥散区域；

- 图像对比度；

- 图像边缘和可见区域情况；

- 难以确定的结构。

不能仅输出：

“This image contains an auroral vortex.”

这类分类结论不能满足要求。

## 7.2 全局提示词

使用以下英文提示词作为首版固定模板：

```
You are analyzing a scientific all-sky auroral image.Describe only morphological structures that are visiblysupported by the image.Focus on:- auroral arc continuity;- dominant directions;- curvature and bending;- local returns or hooks;- crossing or overlapping arcs;- diffuse emissions;- ambiguous or low-contrast structures.Do not infer temporal motion from a single frame.Do not assume that a vortex or spiral exists.Do not force a confident interpretation when thevisual evidence is weak.Avoid assigning a final event-level class label.Return concise scientific observations in valid JSON.Required fields:global_descriptiondominant_structuresarc_continuityvisible_bendingcrossingsdiffuse_emissionvisibility_limitationsuncertain_observations
```

实际调用时需要采用模型适配的多模态 Chat Template。

## 7.3 生成参数

首先使用确定性生成：

- Temperature 设为适用于该模型的确定性设置；

- 禁用随机采样或采用等效贪婪解码；

- 固定最大输出长度；

- 固定系统提示词；

- 固定图像输入处理；

- 记录随机种子及软件版本。

不要凭空假设模型版本支持的全部参数；先进行小规模运行测试。

## 7.4 输出数据

每张图像保存：

```
{  "image_id": "example_id",  "model_id": "record_exact_revision",  "prompt_version": "global_v1",  "global_description": "...",  "dominant_structures": [],  "arc_continuity": "...",  "visible_bending": "...",  "crossings": "...",  "diffuse_emission": "...",  "visibility_limitations": "...",  "uncertain_observations": [],  "raw_response_path": "...",  "parse_success": true}
```

保存原始响应，不允许解析器静默重写模型观察。

JSON 失败可以执行固定重试，但需要记录失败及重试次数。

---

# 8. Phase 3：Patch 级独立理解

本阶段必须真正对候选 Patch 生成文字，而非只输出分类概率。

## 8.1 Patch 输入

对每个选择的候选：

- 使用原始图像像素裁剪；

- 保留候选区域原始宽高比例；

- 记录裁剪坐标；

- 避免任意拉伸导致形态扭曲；

- 必要缩放由模型 Processor 完成；

- 不添加会遮挡极光结构的标记。

## 8.2 Patch 独立提示词

```
You are examining one cropped region from anall-sky auroral image.Describe the visible local morphology only.Focus on:- whether an auroral arc is present;- straight, smoothly curved, sharply bent, or returning geometry;- visible hooks, folds, curls, or winding;- arc continuity;- crossing structures;- localized compactness;- boundaries visible within the crop;- uncertainty and missing context.Do not infer that the region is a vortex merelybecause it is being inspected.Do not infer motion, rotation direction, or time evolutionfrom this single image.Do not use an event-level class name as a substitutefor a visual description.If the evidence is weak, say so.Return valid JSON with:local_descriptionprimary_geometrycurvaturereturning_structurewinding_evidencearc_continuitycrossing_evidencevisibilityuncertain_features
```

## 8.3 重要约束

不允许根据原始正负标签改变提示词。

不能对正图问：

“Describe the vortex.”

对负图却问：

“Describe the normal aurora.”

所有 Patch 必须使用同一种中性观察任务。

## 8.4 局部文本长度控制

使用统一长度范围，初始可测试：

- 短描述：约 20–40 个英文单词；

- 中等描述：约 40–80 个英文单词。

具体长度按内部验证决定。

不能因为正类描述更长、更包含形态关键词，而让 Embedding 模型通过长度和措辞捷径区分类别。

---

# 9. Phase 4：Patch 上下文理解

这是本研究的第一个关键层次化实验。

## 9.1 上下文构造

对候选框 (b_i)：

\operatorname{Expand}(b_i,\rho)  
]

先测试：

[  
\rho=1.5,\ 2.0  
]

边界裁剪需要规范化。

对于靠近 ASI 圆形视场边缘的 Patch，应记录边缘截断情况。

## 9.2 三种观察配置

### L：Patch Only

输入：

[  
P_i  
]

输出：

[  
C_i^L  
]

### C：Patch + Context Image

输入：

[  
(P_i,P_i^{ctx})  
]

输出：

[  
C_i^C  
]

### H：Patch + Context Image + Global Description

输入：

[  
(P_i,P_i^{ctx},C_G)  
]

输出：

[  
C_i^H  
]

如果全局完整图像也输入，必须额外设置 H+，不能与 H 混为一谈。

## 9.3 候选位置标记

对于多图输入，应采用明确顺序：

1. 第一张：当前 Patch；

2. 第二张：扩大上下文；

3. 可选第三张：标注当前候选位置的完整 ASI 图像。

位置标记不得覆盖候选内部的关键结构。

需要在提示词中明确：

“The target of description is the first image. The other images provide context only.”

## 9.4 H 版本提示词

```
You are analyzing a local region of an all-skyauroral image with additional context.The FIRST image is the target patch.The SECOND image provides nearby visual context.The following global description is an imperfectobservation generated by another model pass.It may contain mistakes.Global observation:{global_description}Describe the morphology actually visible inthe target patch.Use the context only when it clarifies continuity,curvature, or local relationships.Do not copy a structure from the global descriptionunless it is supported by the target patch or itsvisible context.If the global description conflicts with the visiblelocal evidence, report the conflict.Do not infer temporal motion or event-level labels.Return valid JSON:local_descriptioncontext_relationprimary_geometrycurvaturereturning_structurewinding_evidencecrossing_evidencevisibilityglobal_context_supportglobal_context_conflictuncertain_features
```

## 9.5 防止全局描述泄漏

对于每张图像，整图描述只能由该图像本身生成。

不能在完整测试折运行时，使用已经根据该图真实框选出来的局部目标描述来修改整图提示词。

全局提示词应与候选坐标、人工框和类别标签无关。

## 9.6 关键机制分析

比较：

[  
C_i^L,\quad C_i^C,\quad C_i^H  
]

考察：

- 形态类型是否改变；

- 描述是否更具体；

- 不确定表述是否减少；

- 是否产生额外的幻觉；

- 是否更符合实际候选结构；

- 是否更有利于定位。

**不能默认 H 比 L 更准确。**

整图先验可能使模型在不明确的 Patch 上“补出”并不存在的形态。

---

# 10. Phase 5：生成描述质量审计

这一步对科研可信度非常重要。

## 10.1 不允许模型自我验证

不能只用同一个 Qwen3-VL-4B-Instruct 再问一次：

“Is your description correct?”

就把结果当作形态真值。

## 10.2 描述审计层次

### A. 格式审计

自动检查：

- JSON 是否有效；

- 是否缺少字段；

- 描述是否为空；

- 是否出现不允许的直接分类标签；

- 是否存在明显时间运动推断；

- 是否包含无法从单帧证实的物理结论。

### B. 稳定性审计

对固定的一小批区域，重复生成或使用等价提示词。

比较：

- 主形态一致率；

- Hook/Curl/Fold 判断稳定性；

- winding evidence 一致性；

- 描述 Embedding 的相似性。

但稳定不等于正确。

### C. 原有 Codex 弱标签对比

可以与已有形态审计结果比对。

必须明确：

这些标签属于自动辅助判断，不等于独立专家真值。

### D. 独立视觉复核

如条件允许，抽取有代表性的 Patch 进行独立人工视觉复核。

建议覆盖：

- 明确可见的局部回折；

- 不完整 Hook；

- 普通平滑弧；

- 交叉弧；

- 弥散发光；

- 低对比度；

- ASI 边缘；

- 目标与上下文存在冲突的区域。

人工复核者应尽量不知道模型对该区域的分类预测。

如果不能获得可靠人工复核，应明确写出这一限制。

## 10.3 质量指标

报告：

- Caption Validity；

- Visual Grounding Error；

- Unsupported Spiral Claim Rate；

- Unsupported Motion Claim Rate；

- Local–Context Consistency；

- Global–Local Conflict Rate；

- Morphology Agreement（仅在可靠标注可用时）；

- Caption Stability。

不得将生成描述与原有 112 条文本相似度高，直接解释为描述真实。

---

# 11. Phase 6：Embedding 语义匹配实验

## 11.1 编码内容

必须使用相同的 Qwen3-VL-Embedding-2B 文本编码设置，分别编码：

- 112 条科学文本；

- 全局描述；

- Patch 独立描述；

- Patch 上下文描述；

- 全局条件 Patch 描述。

记录每种输入的 Embedding 维度与范数。

## 11.2 现有知识库整理

不重新编写 112 条科学文本。

可以根据已有元数据，将其分组为：

- 可见涡旋或局部卷曲相关文本；

- 普通弧线或其他干扰结构；

- 形态中性描述；

- 无法可靠分组的文本。

不能凭空将 Hook 文本与 Curl 文本定义为互斥。

如果文本类别不明确，应保留原始 ID 并降低其监督使用强度。

## 11.3 主要语义分数

定义：

\operatorname{Agg}_{j\in T^+}  
\cos(e_i^L,t_j)  
]

\operatorname{Agg}_{j\in T^+}  
\cos(e_i^C,t_j)  
]

\operatorname{Agg}_{j\in T^+}  
\cos(e_i^H,t_j)  
]

同时测试正负文本 Margin：

[  
m_i^H=  
s_i^{H,+}-s_i^{H,-}  
]

注意负类文本必须具有可信的语义角色。

## 11.4 聚合消融

比较：

- Mean；

- Max；

- Top-K Mean；

- 固定文本组平均；

- 内层验证选择的少量组权重。

初始优先 Mean 或 Top-K Mean。

避免在 150 张正图的小数据条件下学习 112 个独立文本权重，因为它很容易成为高维类别分类器。

## 11.5 需要排除的语义捷径

增加以下对照：

### N1：真实生成描述

### N2：跨图像打乱 Patch 描述

### N3：同一图像内打乱 Patch 描述

### N4：全部候选使用相同通用描述

### N5：只使用生成描述中的结构化标签字段

### N6：只使用自由文本描述

### N7：不经过生成描述，直接图像 Embedding 对科学文本评分

特别注意：

**整图描述如果作为一个对所有候选相同的加性评分，本身不会改变该图内部的候选排序。**

因此，必须通过 Patch 条件描述、候选相关交互或候选相关门控，让全局信息真正影响不同候选的评分。

不能把所有候选分数统一加上一个全局常数，当成定位排序提升。

---

# 12. Phase 7：冻结模型条件下的候选重排序

这个阶段是本项目最重要的决定性实验。

不训练 4B，也不训练 Embedding-2B。

先使用生成描述完成候选重排序。

## 12.1 基础评分

使用：

[  
s_i^{D8}  
]

作为强视觉基线。

## 12.2 描述评分

定义：

m_i^H  
]

或经内部验证选出的简单文本聚合分数。

## 12.3 简单融合

[  
\boxed{  
s_i=  
\tilde s_i^{D8}  
+  
\lambda\tilde s_i^{desc}  
}  
]

其中波浪线表示经训练/内层验证确定的固定校准方式。

建议先测试简单的线性校准，不要一开始使用复杂深度融合。

[  
\lambda\in{0,0.1,0.25,0.5,1.0}  
]

网格仅作建议，可根据实际分数范围调整，但选择过程必须在内层验证完成。

## 12.4 避免候选集不公平

当仅给 Top-N 候选生成描述时，需要特别处理没有描述的候选。

必须实现并报告两种不同设置：

### Setting A：固定候选池重排序

所有比较方法仅在完全相同的 Top-N 候选池内重新排序。

用于研究：

**描述是否改善已经被粗筛选的候选顺序？**

### Setting B：完整系统输出

D8 对全部候选评分。

4B 只对选中子集生成描述。

未选中候选保留 D8 分数，选中候选使用固定校准的融合分数。

最终在全部候选上排序。

用于研究：

**真实粗到细系统是否改善最终定位？**

不能让被描述的候选自动获得额外分数优势，而未描述候选系统性被压低。

例如，不能简单把所有未描述候选的文本分数设为零，却不给完整分数分布做合理校准。

## 12.5 必须对照的方法

| 编号 | 方法                             | 目的           |
| ---- | -------------------------------- | -------------- |
| H0   | D8 原始排序                      | 最强基线       |
| H1   | 整图描述的统一语义评分           | 数学负对照     |
| H2   | Patch Only 描述评分              | 纯局部语言能力 |
| H3   | Patch + Context 描述评分         | 视觉上下文作用 |
| H4   | Patch + Context + Global Caption | 层次化语义作用 |
| H5   | D8 + H2                          | 纯局部融合     |
| H6   | D8 + H3                          | 上下文融合     |
| H7   | D8 + H4                          | 完整层次化融合 |
| H8   | D8 + 打乱 Patch 描述             | 错配对照       |
| H9   | D8 + 打乱全局描述                | 全局先验反事实 |
| H10  | D8 + 通用描述                    | 语言捷径对照   |
| H11  | D8 + 随机文本 Embedding          | 随机特征对照   |

其中：

**H7 vs H6** 是判断全局描述是否提供独立价值的关键比较。

**H7 vs H8/H9/H10** 是判断真实生成文本是否有用的关键比较。

**H7 vs H0** 是判断系统是否真正改善定位的关键比较。

## 12.6 主要指标

- Recall@1 IoU≥0.5；

- Recall@5 IoU≥0.5；

- Mean Best IoU@5；

- Recall@5 IoU≥0.75；

- 图像级 FPR。

保留既有 IoU≥0.3 指标作为辅助。

## 12.7 错误修复分析

对于原来 D8 的排序错误图像，逐张统计：

- 目标候选是否进入 4B 描述池；

- 4B 是否正确描述目标形态；

- 描述是否提高了目标候选排名；

- 是否成功进入 Top-5；

- 是否出现新的负图误检；

- 是否导致原本正确的图像变错。

输出：

```
results/error_recovery_per_image.csvreports/reranking_error_recovery.mdfigures/recovered_cases/figures/degraded_cases/
```

### Gate 2

如果 H7 不优于 H0，且不优于 H8/H10，不应直接训练复杂融合网络。

先判断失败来自：

- 4B 生成描述不可靠；

- 文本 Embedding 不区分相关形态；

- 候选池覆盖不足；

- 相似度聚合策略不合适；

- 科学知识库与真实目标存在语义不匹配。

不得直接通过加大 MLP 深度来掩盖失败。

---

# 13. Phase 8：层次化可靠性建模

仅在冻结描述实验显示有效互补性后进入本阶段。

这是潜在的主要方法创新模块。

## 13.1 理论假设

令：

[  
z_i  
]

表示候选区域真实但不可直接观测的局部形态信息。

由 4B 生成的文本描述记为：

[  
c_i  
]

假设它是一个带噪观测：

h(z_i)+\epsilon_i  
]

其中：

[  
\epsilon_i  
]

代表生成过程引入的形态判断误差、上下文诱导误差和语言表达偏差。

这只是建模假设，不应宣称生成文本真实误差满足独立高斯分布。

模型需要估计：

**当前候选的描述是否值得信任？**

## 13.2 可靠性指标

构造可靠性特征：

[  
q_i  
]

可以包含：

- Patch 独立描述与上下文描述的语义一致性；

- 上下文描述与全局条件描述的一致性；

- 生成描述中的 uncertainty 字段；

- 是否出现局部—全局冲突；

- 重复生成时的稳定性；

- 正负科学文本 Margin；

- 候选图像对比度；

- 图像边缘截断情况。

不允许直接把 4B 自报的 confidence 当作真实概率。

不允许用测试框 IoU 或测试类别标签构建可靠性特征。

## 13.3 门控融合

[  
g_i=\sigma(f_\theta(q_i))  
]

[  
\boxed{  
s_i=  
s_i^{D8}  
+  
g_i\lambda s_i^{desc}  
}  
]

第一版使用：

- Logistic Regression；

- 或只有一层隐藏层的小型 MLP。

由于数据规模小，优先使用少量可靠性特征和强正则化。

## 13.4 关键理论目标

研究的是一种**带噪生成语义的风险控制问题**：

当描述可靠时，允许语言分支改变排序；

当描述不可靠时，尽可能退回基础视觉评分。

这不是无条件保证性能不下降。

只有在可靠性指标与真实增益具有足够相关性、校准合理且验证分布可迁移的条件下，门控才可能减少负迁移。

必须明确区分数学设计动机和经实验证明的性质。

## 13.5 门控对照

比较：

- 无门控融合；

- 固定门控；

- 基于一致性的规则门控；

- 学习型门控；

- 随机门控；

- 相同参数预算但不使用可靠性特征的 MLP；

- 纯视觉门控。

若学习门控不如简单固定融合，不应保留它。

## 13.6 防止门控退化

需要检查：

- 所有门控是否接近零；

- 是否只利用 D8 分数重新分类；

- 是否只利用位置或亮度；

- 是否对所有负图关闭语言分支；

- 是否真正利用描述与局部视觉证据的一致性。

记录门控分布与逐图增益。

---

# 14. Phase 9：可选的描述选择与层次融合创新

本阶段不是必要条件，只有前期证据支持才执行。

## 14.1 核心问题

三种描述：

[  
C_i^L,C_i^C,C_i^H  
]

不一定同样可靠。

全局信息可能帮助一些目标，也可能误导另一些目标。

因此可以进一步学习：

[  
w_i^L,w_i^C,w_i^H  
]

满足：

[  
w_i^L+w_i^C+w_i^H=1  
]

[  
w_i^\cdot\ge0  
]

构造：

w_i^Ls_i^L  
+w_i^Cs_i^C  
+w_i^Hs_i^H  
]

使用低容量权重模型。

## 14.2 需要比较

- 只使用 Patch；

- 只使用 Context；

- 只使用 Global-Conditioned Patch；

- 三者平均；

- 验证集固定融合；

- 学习型层次加权。

如果学习型加权只是在小训练集上过拟合，不应作为主要创新。

## 14.3 反事实检验

固定同一个 Patch：

1. 使用正确的全局描述；

2. 使用其他图像的全局描述；

3. 不提供全局描述。

观察：

- 生成形态是否改变；

- 改变是否有可见依据；

- 对定位排名的影响；

- 对不确定性的影响。

这能检验模型是否容易受到错误全局先验影响。

不能将此类控制实验直接等同于严格因果效应识别。

---

# 15. Phase 10：可选边界框精化

仅在前面定位排序有效、且 Oracle 证实存在显著几何瓶颈时执行。

## 15.1 优先策略

先测试轻量框精化，不引入完整 YOLO/DETR。

输入：

- 原始候选视觉 Embedding；

- 原始框坐标；

- 周围上下文视觉特征；

- 可选生成描述 Embedding。

输出：

[  
(\Delta x,\Delta y,\Delta w,\Delta h)  
]

使用标准相对框参数化。

## 15.2 必须独立比较

- 纯视觉框回归；

- 视觉 + 上下文回归；

- 视觉 + 生成描述回归；

- 视觉 + 生成描述 + 可靠性门控。

要求相同参数预算。

若生成描述没有改善定位框精度，就不要将文本条件回归作为论文主要贡献。

## 15.3 特别说明

全局描述不包含精确像素位置，因此不能假设它天然支持 XYWH 回归。

描述分支主要负责语义判别。

几何边界仍需靠局部空间信息和人工框监督学习。

---

# 16. 正式五折实验设计

## 16.1 数据划分

使用经过核查的事件/日期分组五折。

每个模型：

至少三个随机种子。

所有模型选择与超参数调整应在外层训练折的内部验证中进行。

## 16.2 公平的计算预算

分别记录：

- 每张图像调用 4B 的次数；

- 生成的 Patch 数量；

- 总输入视觉 Token；

- 总输出 Token；

- GPU 峰值显存；

- 每图总推理时间；

- 描述缓存大小；

- Embedding 编码时间；

- 排序时间。

报告冻结 4B 的额外计算成本，而不能只报告轻量融合模型的参数量。

## 16.3 缓存要求

所有描述缓存应以以下信息确定身份：

- image_id；

- proposal_id；

- box coordinates；

- crop scale；

- model revision；

- processor revision；

- prompt version；

- generation configuration；

- global caption ID；

- source image checksum。

同样输入不得在不同实验中隐式使用不同的生成描述。

## 16.4 主指标

- Recall@5 IoU≥0.5；

- Mean Best IoU@5；

- FPR。

辅助：

- Recall@1 IoU≥0.5；

- Recall@5 IoU≥0.75；

- Top-N Oracle Coverage；

- Negative Image False Positive Rate；

- Candidate Ranking Improvement；

- Caption Reliability；

- Inference Cost。

## 16.5 统计分析

按独立事件或经核实的组进行配对 Bootstrap。

报告：

- 逐折结果；

- 三种子结果；

- 配对差异；

- 95% 置信区间；

- 成功修复和新增错误的数量；

- 负样本 FPR 变化；

- 关键子群分析。

不要将每个 Patch 或重复生成的 Caption 当作独立统计样本。

---

# 17. 必须执行的科研消融

## 17.1 全局语义贡献

[  
H7-H6  
]

检验整图描述是否带来增益。

## 17.2 局部上下文贡献

[  
H6-H5  
]

检验周围视觉上下文是否有用。

## 17.3 生成文本贡献

[  
H7-H0  
]

检验是否超过原始强基线。

## 17.4 描述对应关系贡献

[  
H7-H8  
]

检验正确 Patch 描述是否优于打乱描述。

## 17.5 全局条件真实性

[  
H7-H9  
]

检验正确全局描述是否优于错误全局描述。

## 17.6 科学文本知识库贡献

在相同生成描述下，比较：

- 原有 112 条科学文本；

- 仅正类聚合；

- 正负文本 Margin；

- 随机文本子集；

- 非语言学习原型；

- 直接对生成描述训练的小型分类器。

这里必须特别警惕：

生成描述本身可能已经包含类别判别信息。

如果一个简单的 Caption 二分类器已经达到相同效果，而现有 112 条科学文本没有额外贡献，说明收益来自 4B 的视觉语义转换，不应归功于科学知识库对齐。

## 17.7 可靠性门控贡献

比较：

- 固定融合；

- 规则门控；

- 学习门控；

- 随机门控；

- 纯视觉门控。

## 17.8 多尺度上下文贡献

比较：

[  
\rho=1.0,\ 1.5,\ 2.0  
]

其中 (\rho=1.0) 为局部无扩展条件。

## 17.9 推理预算贡献

比较：

- Top-10；

- Top-20；

- Top-40；

- 可行情况下 Top-60。

绘制性能—成本曲线。

不允许只报告最贵的配置而不说明其相对收益。

---

# 18. 可解释性与错误分析

必须生成真实 ASI 图像可视化。

每张案例展示：

1. 整图；

2. 人工框；

3. D8 Top-5；

4. HVRG Top-5；

5. 候选 Patch；

6. Context Patch；

7. 全局生成描述；

8. 局部独立描述；

9. 全局条件描述；

10. 与科学文本的相似度；

11. 门控权重；

12. 最终排名改变。

至少包含以下案例类型：

### A. HVRG 成功修复 D8 错误

### B. D8 正确、HVRG 反而错误

### C. 4B 生成不存在的 Spiral

### D. 4B 正确表示 uncertain

### E. 全局描述帮助理解局部 Hook

### F. 全局描述诱导错误局部解释

### G. 正确候选未进入 4B 候选池

### H. 原始候选框几何上限不足

分析必须区分：

- Caption 内容错误；

- Caption 正确但 Embedding 匹配错误；

- Embedding 匹配正确但融合排序错误；

- 目标根本不在被描述候选中。

---

# 19. 必须实现的单元测试

至少覆盖：

1. 模型版本和 Processor 配置正确。

2. Qwen3-VL-4B-Instruct 参数全部冻结。

3. Qwen3-VL-Embedding-2B 参数全部冻结。

4. 全局描述不读取人工框。

5. Patch 描述不读取正负标签。

6. 生成任务输出结构化字段有效。

7. JSON 解析失败有明确记录。

8. Patch 坐标与原图对应正确。

9. 上下文裁剪不越界。

10. ASI 视场边缘处理正确。

11. Patch 和 Context 输入顺序正确。

12. 缓存 Key 能区分所有生成条件。

13. 文本 Embedding 正确归一化。

14. 科学文本 ID 不发生错位。

15. 固定全局加性评分不会被错误解释为排序提升。

16. 打乱描述对照确实打乱候选对应关系。

17. 未描述候选的融合评分协议一致。

18. 阈值只从内层验证选择。

19. 相同原图及其 Patch 不跨折。

20. 正图目录重复不造成跨折泄漏。

21. 测试集不参与文本子集选择。

22. 正负类使用相同提示词。

23. 训练仅更新声明的轻量参数。

24. 参数梯度不为异常零值。

25. 每折测试预测可从缓存和配置复现。

26. 计算成本有日志。

27. 模型失败或截断不会被静默替换为假结果。

28. 所有指标能够从逐图预测重新计算。

---

# 20. 实验阶段停止条件

## Gate 0：工程完整性

未确认数据、模型、基线、候选协议之前，不开展正式实验。

## Gate 1：候选覆盖率

确认 Top-N 具有足够的真实目标覆盖率。

如果低于需求，先调整候选预算，不直接训练重排序模型。

## Gate 2：描述有效性

4B 必须能够在代表性样本中生成可用的局部几何描述。

如果大量描述只包含普通模板词或幻觉 Spiral，应先完善中性视觉提示词。

但提示词优化只能在开发划分中进行。

## Gate 3：冻结重排序

HVRG 的真实描述至少应相对于打乱描述和通用描述产生合理、可复核的排序收益。

若无法证明真实描述具有区域特异作用，不进入大规模学习型融合。

## Gate 4：强基线增量

冻结融合或小型门控应在内部验证中显示相对 D8 的增量潜力。

如果仅优于 Frozen Qwen，而无法超过 D8，必须如实报告。

## Gate 5：全局层次化价值

H7 应与 H6 公平比较。

如果全局描述没有贡献，应保留更简单的 Patch + Context 方法，而非强行使用完整层次化结构。

## Gate 6：最终正式评价

只有通过固定五折、三随机种子和可信配对统计，才能给出正式方法结论。

---

# 21. 最终需要生成的科研图表

### Figure 1：完整 HVRG 架构图

包括：

- Global ASI Observation；

- Local Patch Observation；

- Context-Aware Patch Observation；

- Generated Caption Encoding；

- Scientific Text Knowledge Base；

- Visual Baseline；

- Reliability-Aware Fusion；

- Proposal Re-ranking。

### Figure 2：典型全局与局部描述

显示真实图像及对应描述。

### Figure 3：Top-N Oracle Coverage

研究描述预算与候选覆盖率。

### Figure 4：不同描述模式对比

L、C、H 三种条件。

### Figure 5：语义匹配热图

展示生成描述和 112 条文本的相似度。

### Figure 6：冻结重排序结果

展示 H0–H11。

### Figure 7：真实描述与随机描述对照

验证语义对应关系。

### Figure 8：可靠性门控机制

包含门控分布与错误修复能力。

### Figure 9：性能—计算成本曲线

不同 Patch 生成预算。

### Figure 10：成功与失败案例

必须包含生成幻觉和全局上下文误导案例。

---

# 22. 最终交付文件

至少生成：

```
reports/    phase0_data_audit.md    model_environment_audit.md    baseline_reproduction.md    candidate_oracle_analysis.md    global_caption_analysis.md    local_caption_analysis.md    context_caption_analysis.md    hierarchical_caption_analysis.md    caption_quality_audit.md    embedding_alignment_analysis.md    frozen_reranking_results.md    reliability_fusion_results.md    ablation_results.md    statistical_analysis.md    inference_cost_analysis.md    failure_case_analysis.md    FINAL_RESEARCH_CONCLUSIONS_中文.md
```

必须同时保存：

- 原始生成文本；

- JSON 结构化描述；

- 提示词版本；

- 模型版本；

- 候选坐标；

- 每个候选的不同描述；

- 全局与局部 Caption Embedding；

- 与 112 条文本的相似度；

- 强基线评分；

- 最终融合评分；

- 每折每种子逐图预测；

- 所有 Checkpoint；

- 训练日志；

- 统计原始数据；

- 真实图像可视化；

- 完整执行配置。

不得只提交平均指标表。

---

# 23. 论文层面的理论分析任务

本研究不能把两个预训练模型简单串联称作新理论。

需要研究一个明确的带噪语义中介模型。

## 23.1 建模

设：

[  
Z_i  
]

表示候选的潜在真实局部形态。

[  
C_i  
]

表示由 4B 生成的文本描述。

[  
Y_i  
]

表示候选的定位相关标签。

研究：

[  
P(Y_i\mid I_i,C_i,C_G)  
]

与：

[  
P(Y_i\mid I_i)  
]

之间是否存在可利用的预测差异。

注意：

如果 (C_i) 完全由同一幅已观测图像确定，那么按照信息处理不等式，生成描述不能增加关于真实标签的原始信息总量。

因此不允许声称：

“文本生成创造了图像中不存在的新信息。”

正确的理论方向是：

**生成描述作为一种有结构的语义中介，有可能使有限容量的下游定位模型更容易提取预训练 Instruct 模型已经掌握、但原始 Embedding 相似度没有有效利用的形态知识。**

## 23.2 全局—局部建模

研究：

[  
P(Z_i\mid I_i,I_i^{ctx},C_G)  
]

相比：

[  
P(Z_i\mid I_i)  
]

是否更容易做出有根据的局部形态判断。

需要解释全局先验与局部证据发生冲突时的处理机制。

## 23.3 可靠性融合

用可靠性门控解决描述错误引起的负迁移问题。

分析：

[  
s_i=s_i^{base}+g_i\Delta s_i  
]

其中：

[  
\Delta s_i=s_i^{desc}  
]

检验 (g_i) 是否能预测描述分支的实际纠错价值。

不能仅证明 (g_i) 与生成描述的一致性相关，而应尽可能检验它与真实定位增益的关系。

## 23.4 理论与实验对应

论文中每个理论命题必须有对应实验。

| 理论假设                       | 必要实验                        |
| ------------------------------ | ------------------------------- |
| 全局上下文可以改善局部形态估计 | H4 vs H3                        |
| 生成语义能够改善定位决策       | H7 vs H0                        |
| 真实描述具有对应关系价值       | H7 vs H8/H10                    |
| 正确全局先验有实际贡献         | H7 vs H9                        |
| 可靠性门控能够减轻负迁移       | 固定融合 vs 学习门控            |
| 科学文本库提供独立贡献         | 112 文本 vs 直接 Caption 分类器 |

不允许只以特征可视化或单个案例支持全部理论结论。

---

# 24. 推荐执行顺序

请严格按下面顺序执行。

## 第一批：必须完成

1. 创建 AuroraAlign-HVRG 独立项目。

2. 核查数据和基线。

3. 确认 Qwen3-VL-4B-Instruct 能正确加载。

4. 计算 Top-N 候选覆盖率。

5. 确定 Patch 预算。

6. 在训练/开发划分生成整图描述。

7. 生成 Patch Only 描述。

8. 生成 Patch + Context 描述。

9. 生成 Global-Conditioned Patch 描述。

10. 检查输出格式、幻觉和描述差异。

11. 缓存全部文本及 Embedding。

## 第二批：冻结语义评估

12. 比较不同描述方式与 112 条文本的相似度。

13. 执行 H0–H11 冻结重排序。

14. 分析正确候选是否被重新排入 Top-5。

15. 分析对负图 FPR 的影响。

16. 执行描述打乱、全局描述打乱和通用描述对照。

## 第三批：有条件训练

17. 若冻结实验有效，训练轻量可靠性门控。

18. 与固定融合、普通 MLP 和纯视觉门控比较。

19. 如有独立证据，再尝试层次化描述选择。

20. 如 Oracle 支持，再单独评估轻量 XYWH 精化。

## 第四批：正式科研验证

21. 完成五折三随机种子评价。

22. 完成配对统计。

23. 完成性能—成本分析。

24. 完成错误案例可视化。

25. 形成中文科研总结及完整复现实验包。

---

# 25. 必须回答的最终科研问题

最终报告必须逐条回答：

1. Qwen3-VL-4B-Instruct 对 ASI 整图的描述是否具有实际可见依据？

2. 对 Patch 的形态描述是否比整图描述更有定位价值？

3. 增加 Context 图像是否改善局部形态理解？

4. 增加 Global Caption 是否进一步改善局部形态理解？

5. Global Caption 是否会诱发局部结构幻觉？

6. 生成描述是否能映射到现有 112 条科学文本的语义空间？

7. 这些相似度是否真正改善正确候选的排名？

8. 是否超过非语言类别原型 D8？

9. 随机打乱描述后，性能是否下降？

10. 不使用 112 条科学文本、直接使用 Caption 分类器时，性能如何？

11. 可靠性门控是否确实减少错误描述的负迁移？

12. 生成 10、20、40、60 个 Patch 的性能和计算成本如何？

13. 系统提升主要来自局部理解、上下文理解、科学文本知识还是融合机制？

14. 结果是否在五折、多随机种子下保持稳定？

15. 目前是否有足够证据支持作为具有独立方法创新的 SCI 一区论文主线？

如果实验不支持某个假设，明确写出不支持，不得为了维持研究路线而忽略负面结果。

---

# 26. 最终验收标准

本项目必须交付一个可以独立复现的、实际运行过的研究系统。

合格交付包括：

- 可运行源代码；

- 固定模型及环境；

- 完整生成提示词；

- 全局 Caption 数据；

- Patch Caption 数据；

- 上下文 Caption 数据；

- 全局条件 Patch Caption 数据；

- 对应文本 Embedding；

- 真实候选预测；

- D8 基线对照；

- 全套消融；

- 跨折统计；

- 错误分析；

- 计算开销；

- 中文总结。

所有报告应明确区分：

- 已执行；

- 已实现未运行；

- 运行失败；

- 因资源限制跳过；

- 实验结果不支持研究假设。

不能虚构不存在的训练结果、统计显著性或人工专家审计结果。

**现在开始执行 Phase 0–1，并在完成数据与候选覆盖率审计后，开展 Qwen3-VL-4B-Instruct 的全局及 Patch 分层描述生成。整个项目的主要目标始终是证明：层次化生成语义是否在现有强视觉定位模型之上，提供了真实、可靠、可归因的定位增量。**
