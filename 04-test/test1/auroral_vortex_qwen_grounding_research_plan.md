# 基于视觉驱动知识检索、Qwen3-VL 与 Grounding DINO 的涡旋极光定位：完整研究与实施方案

> 版本：v1.0（2026-11-23）  
> 定位：可执行的研究设计文档，不代表已经验证的实验结论。  
> 核心目标：在尽量不使用目标领域训练框标注的条件下，从全天空极光图像中定位涡旋结构，并验证知识检索和自适应语言描述是否真正改善检测。

## 0. 执行摘要与关键决定

**推荐第一版：** 参考涡旋图片 → Qwen3-VL-Embedding 检索专业语料 → Qwen3-VL-Instruct 生成图像相关的短视觉描述 → Grounding DINO 产生高召回候选框 → Qwen3-VL-Embedding 对候选图像区域重排序 → 输出边界框与证据。

**不要一开始做的事：** 不直接把 Qwen3-VL-Embedding 的单个全局向量接一个随机初始化的检测头，也不立即将整套系统称为“无监督检测”。前者缺少空间特征与训练信号，后者忽略各个预训练模型接受过的监督。

**第一个必须回答的技术问题：** Grounding DINO 是否能在真实极光图中提出覆盖涡旋的候选框？如果候选召回率很低，后续重排序无法补救，必须先改候选生成。

**第一个必须回答的科学问题：** 视觉样例检索和图像自适应描述，比固定类别词 `auroral vortex` 是否提供可复现、可泛化的增益？

## 1. 任务定义及边界

### 1.1 输入、输出和单位

- 输入：单张极光图像 `I`（可扩展为连续图像序列）；原始图像尺寸 `W × H`；可选的观测站、时间和仪器元数据。
- 输出：0 到多个 `auroral_vortex` 候选，包含像素边界框 `[x_min,y_min,x_max,y_max]`、综合分数、文本证据及系统版本。
- 坐标：统一使用**原始图片像素坐标**，左上为 `(0,0)`，右下为 `(W,H)`；所有模型内部归一化坐标都在适配层转换。
- 不存在目标时：必须允许空列表 `[]`，不能强制每张图片都有一个涡旋。
- 多目标：一张图片允许多个涡旋框。重叠目标的处理要有固定去重规则。
- **科学定义待确定**：涡旋、spiral、curl、fold 是否构成互斥类别？涡旋结构的边界依据是什么？应由极光领域专家预先写出标注规范。

### 1.2 三种不同的目标

1. **主任务：** 对涡旋结构进行 Bounding Box 定位。
2. **辅助任务：** 识别存在/不存在涡旋；保留相似非涡旋负样本。
3. **后续扩展：** 涡旋中心、骨架、形态分割、时间追踪和地理坐标映射；不与第一轮实验混在一起。

### 1.3 学习范式的准确表述

第一阶段称为 **知识引导的零样本/开放词汇定位**（未使用目标领域训练框）；人工挑选的正例图片本身带有弱类别信息。若用伪框再训练检测头，则称为**伪标签自训练**；若使用图像级标签训练则称为**弱监督**。应明确区分“未使用目标领域框标注”和“完全无监督”。

## 2. 系统总架构

```mermaid
flowchart TD
    A[典型涡旋参考图像] --> B[Qwen3-VL-Embedding]
    C[论文与图注语料库] --> D[分块与文本向量化]
    B --> E[跨模态语料检索]
    D --> E
    E --> F[来源核验与相关知识]
    G[待检测极光图] --> H[Qwen3-VL-Instruct]
    F --> H
    H --> I[自适应短视觉描述]
    G --> J[Grounding DINO]
    I --> J
    J --> K[候选框与裁剪图]
    K --> L[Embedding 区域重排序]
    I --> L
    L --> M[坐标还原、阈值、去重]
    M --> N[框、分数、证据]
```

**两条可分开评估的链路：** A–F 是检索质量实验；G–N 是定位质量实验。不要只报告端到端结果，否则无法辨别哪个组件贡献了增益。

## 3. 数据工作：从科学定义开始

### 3.1 原始数据台账

每张图维护唯一 `image_id`、相对路径、图像宽高、原始观测时间（UTC）、台站/仪器、波段/通道、曝光或预处理、`event_id`、可见性与质量标记。保留原始图像，不要直接覆盖。归档处理参数以确保可逆或可追踪。

示例 `images.csv` 表头：

```csv
image_id,path,event_id,station_id,time_utc,width,height,channel,quality_flag,split
```

### 3.2 数据拆成三个互不混淆的集合

- `reference_gallery/`：少量人工确认的典型涡旋图片及可选局部裁剪，用于知识检索和原型研究；避免从最终测试事件中挑选。
- `unlabeled_pool/`：实际待定位的大量图像；可用于零样本推理和后续伪标签研究。
- `expert_eval/`：独立专家标注的评测集，含正例、空图和困难负例；**只评估，不用它选择提示词或调阈值**。

另外设 `development/`：用于小规模提示词迭代、阈值设定、分数校准。最终测试集在方法冻结前不要查看聚合成绩。

### 3.3 科学标注规范

至少写明：

1. 什么是“涡旋”的可观察判据，是否需要时间序列证据；
2. 框是包围可见旋绕区域还是相关的完整极光弧；
3. 部分可见、截断、极弱对比度的案例如何标；
4. 一张图多个相邻涡旋的拆分规则；
5. 同一结构跨时间帧的 `track_id` 是否需要；
6. 专家无法判断时使用 `uncertain`，不要强行标正/负。

建议双人独立标注一批图片，计算存在性一致率、框间 IoU 分布，分歧由第三人裁决。边界固有模糊时，应报告这种不确定性。

### 3.4 防止数据泄漏

连续图像同一 `event_id` **只能出现在一个 split**。还应按观测日期、台站做外部泛化实验。相近时间的连续帧可能几乎一样，随机逐帧切分会高估精度。来自论文的参考图和待测图片如有重合事件，需要排除或单列报告。

## 4. 领域语料库建设

### 4.1 来源与准入

优先同行评议的空间物理、极光形态论文、官方观测说明、论文图注和方法章节。记录 DOI、标题、作者、年份、页码/图号、许可信息和源链接。检索可使用 `auroral vortex`, `auroral spiral`, `auroral curl`, `auroral fold`, `all-sky imager`, `auroral skeleton` 等词，但不要将这些词预先等同。

**特别重要：图注。** 论文图注通常更直接描述视觉形态、观测仪器和时间；可以和正文分别建立索引，以便评估哪种知识最有帮助。

### 4.2 清洗与分块

1. 获取可合法使用的全文和图注；去页眉页脚、乱码、重复参考文献。
2. 按段落/语义边界切分；初期可试 150–400 英文词/片段，并保留上下文重叠；这是实验起点，不是模型硬约束。
3. 每个 chunk 记录 `chunk_id`, `paper_id`, `section`, `text`, `figure_id`, `source_url`。
4. 标识语料类型：**可从单帧直接观察的形态特征**、**必须从连续帧推断的运动特征**、**物理机制/环境信息**。
5. 不要把后两类直接冒充“单张图可见”的证据。
6. 对 OCR、扫描图注以及机器翻译段落进行抽样人工核查。

### 4.3 文本检索库

对所有 chunk 使用 **同一版本**的 Qwen3-VL-Embedding 文本编码器；向量进行规范化并建立近邻索引（小规模可以直接矩阵乘法，规模大再用 FAISS 等）。保存模型版本、提示模板、维度、编码参数、chunk 哈希。检索结果必须连同来源一起返回。

## 5. 参考图像驱动的知识检索

### 5.1 参考图像准备

每个正例尽量包括原图与涡旋局部裁剪，裁剪保留一定周边极光弧上下文。按完整/部分旋绕、尺度、亮度和观测条件分层选择；避免只挑最清晰的正例。可增加与涡旋相似但不满足定义的负参考，例如普通弯曲结构。

### 5.2 编码与相似度

对参考图像计算 `v_i = E_img(I_i)`，对语料计算 `t_j = E_text(T_j)`，用规范化向量点积近似余弦相似度：

`S_ij = cos(v_i, t_j)`。

比较四种聚合方式：

1. 单一参考图像；
2. 多图平均 `mean_i S_ij`；
3. 多图最大 `max_i S_ij`；
4. 先聚类视觉原型，在每组内检索后进行多样化融合。

可探索对比式分数：`score(T) = sim(positive_refs,T) - lambda * sim(negative_refs,T)`。这里的 `lambda` 仅用开发集调整，不能根据最终测试集调。

### 5.3 语料排序和去噪

先取较大候选集合（如 Top-50），去同一论文相邻重复片段、去与任务无关但因绿色/天空等特征高分的片段。可由 Qwen3-VL-Instruct 将其分成可见形态证据、运动证据和非视觉物理解释；重要陈述必须保留引文 ID。建议专家抽检 Top-20。

### 5.4 检索实验指标

- `Precision@5/10/20`：检索段落中经专家认为与涡旋可见形态有关的比例。
- `nDCG@K`：专家给 0/1/2 分相关性时的排序质量。
- `Recall@K`：仅当有相对完整的相关文献/段落标注集合时报告。
- 额外记录同一论文重复度、图注覆盖比例和不同涡旋形态的覆盖率。

基线：关键词 BM25、固定文本 Embedding 检索、原图检索、局部裁剪检索、多正例检索、正负对比检索。

**第一道门槛：** 如果图像检索不比关键词检索更相关，不能默认这一步带来知识增益。可以转向图注索引、图文混合查询或人工选出的高质量知识卡片。

## 6. Qwen3-VL-Instruct：知识到自适应视觉描述

### 6.1 输入组织

给生成模型提供：

- 当前待检测图片（视觉上下文）；
- 经过核验的 Top-K 知识片段及稳定 `chunk_id`；
- 任务说明、非涡旋鉴别要求、图像观测局限；
- 可选的图像台站/波段信息（如果模型实际有权使用）。

不建议每次把整篇论文塞进模型。先检索短而相关的证据，再生成可视觉观察的描述。

### 6.2 推荐系统指令（可直接用于试验）

```text
你是辅助极光图像研究的视觉知识分析器。请依据所给文献证据和当前图像，
生成适合定位“涡旋极光”的简短视觉描述。不得假定每张图一定有涡旋。
将直接可从当前单帧观察到的形态证据与需要时间序列或物理测量的结论分开。
考虑普通弯曲极光、fold、curl 等形态混淆。若图像证据不足，请明确表示不确定。
每条描述尽量包含可观察的几何或相对位置特征，不引用没有证据的物理机制。
保留支持该描述的文献 chunk_id；禁止编造引用。
允许自主决定描述条数、内容和侧重点，不要求固定形态类别。
```

### 6.3 稳定接口与自由语义

模型可自由生成不同内容和描述数量，但返回**最小稳定封装**供程序解析：

```json
{
  "hypotheses": [
    {"text": "A localized curved auroral emission with a possible spiral-like turn", "evidence_ids": ["chunk_0042"]},
    {"text": "A bent arc without sufficient evidence for a vortex", "evidence_ids": ["chunk_0081"]}
  ],
  "insufficient_visual_evidence": false
}
```

上述文字是示意，并非领域定义或真实模型输出。可以让 `hypotheses` 数量动态变化，但机器接口名称不宜变化。自由描述必须经过长度限制、去重、引文合法性和危险格式检查。将需要喂给检测器的短描述与供审计的长解释分开。

### 6.4 防止确认偏差

Qwen 可能因为提示词暗示而把普通弯曲极光描述成涡旋。必须：

- 允许“无涡旋/无法判断”；
- 生成支持和反对两类候选描述；
- 在空图和困难负样本上评价误报；
- 比较“看当前图片生成的描述”和“只看知识、不看图片的描述”；
- 不用 Qwen 自己的理由来证明它自己的定位正确。

### 6.5 对比 Prompt 策略

P0 固定类别词；P1 人工专家固定形态描述；P2 文献知识自动摘要（不看图）；P3 图片条件自适应描述（不使用检索）；P4 图片 + 检索知识自适应描述（完整方案）。所有版本记录生成模型版本、temperature、随机种子、token 限额。

## 7. Grounding DINO 候选框生成：第一版核心

### 7.1 为什么选择

Grounding DINO 接收 `(image, text)`，将语言表达与区域检测结合，输出候选框及文本关联分数。它是现成的开放词汇检测器，因此可以先研究知识描述有没有帮助，而不训练新检测头。

**首选实施：** 可本地运行的开源 Grounding DINO 权重/官方实现。更新的 API 型版本可能存在服务、许可和复现条件差异，不能未经确认就当作可离线部署权重。

### 7.2 基线配置与文本适配

固定图像预处理、分辨率、模型权重、box/text threshold、去重规则。将 Qwen 产生的多条自由描述逐条转为 Grounding DINO 易处理的短候选短语；不要直接输入大段论文。某些文本引导检测器对短词组通常更稳健，但此处必须实测，而非预设。

伪代码（**非可直接运行的官方 API**）：

```python
for image in images:
    descriptions = generate_visual_descriptions(image, retrieved_evidence)
    candidates = []
    for text in descriptions:
        candidates += grounding_dino_detect(image, text, box_threshold=0.15)
    candidates = restore_original_pixel_coords(candidates, image.size)
    candidates = deduplicate_boxes(candidates, iou_threshold=0.6)
```

阈值 `0.15` 和 `0.6` 只是实验初值，应在开发集选择。实际的 Grounding DINO 预处理、坐标与后处理按官方接口实现。**先以较高召回为目标，不先追求精准。**

### 7.3 必查边界条件

- 输入缩放和 letterbox 后，框能否还原到原图；
- `xyxy` 与 `cxcywh` 是否混淆；
- 多提示词生成的重复框如何合并；
- 无目标图片是否输出空集合；
- 极小/边缘/截断结构是否被漏掉；
- 框是否越界或面积为零；
- 单帧是否出现多个不同涡旋；
- 对强亮度、低对比度、星光背景或地平线污染是否敏感。

### 7.4 先测候选召回上限

候选框召回：一张图每个真实涡旋，只要存在至少一个候选与其 IoU 达设定阈值，即视为被候选集覆盖。分别在 `IoU≥0.3`、`≥0.5` 下报告；小尺度/边界模糊场景可以增加中心落点或距离容差，但必须事先定义。记录每图候选数量与候选召回曲线。

如果候选召回率低，**Embedding 无法让不存在的框重新出现**。应先试高分辨率/图像切块、多提示词、Qwen3-VL 直接 Grounding 或弱监督候选生成，而非优先调重排序权重。

## 8. Qwen3-VL-Embedding 候选区域重排序

### 8.1 基本操作

对 Grounding DINO 的每个候选框裁剪图像，增加不同程度上下文边距（如框大小的 0%、15%、30%，开发集确定）。使用 Qwen3-VL-Embedding 对每个裁剪区域与描述分别编码：

`v_i = E_img(Crop(I, b_i))`, `t_j = E_text(description_j)`。

`s_ij = cos(v_i, t_j)`，形成候选 × 描述相似度矩阵。

### 8.2 多描述聚合

比较最大值、平均值、top-m 平均及有置信度权重的聚合：

`s_emb(b_i) = aggregate_j(s_ij)`。

若同时存在反证描述，可探索：

`s_contrast = aggregate(positive_texts) - beta * aggregate(negative_texts)`。

这种差分策略需要开发集调参，并不能保证 Embedding 能可靠区分涡旋与形似的非涡旋。

### 8.3 与检测分数融合

示例：

`score_final(b) = λ * calibrate(score_det(b)) + (1-λ) * calibrate(score_emb(b))`。

检测分数和余弦相似度不是同一种概率；必须先做尺度校准或学习排序函数。只使用开发集选 λ、阈值和 NMS 参数，最终测试集仅运行一次冻结方案。

### 8.4 重排序的输出

```json
{
  "image_id": "aurora_001",
  "detections": [
    {
      "label": "auroral_vortex",
      "bbox_xyxy_px": [120, 80, 260, 230],
      "detector_score": 0.42,
      "embedding_similarity": 0.71,
      "final_score": 0.63,
      "description_id": "desc_01",
      "evidence_ids": ["chunk_0042"]
    }
  ]
}
```

分数全为虚构示例；真实分数不是自动校准的概率。最终输出应记录相关模型版本和配置哈希。

## 9. 评价方案与研究假设

### 9.1 主要假设

- H1：视觉样例驱动检索能够比纯关键词检索找到更相关的**可视形态**知识。
- H2：知识增强的动态描述比固定文字提高目标候选召回或最终定位表现。
- H3：Embedding 区域重排序能减少普通弯曲极光等困难负样本误检，同时尽量不降低召回。
- H4：改进在不同事件/台站、不同涡旋形态及低标注条件下仍然存在。

### 9.2 完整实验矩阵

| 编号 | 语料与描述 | 检测 | 重排序 | 目的 |
|---|---|---|---|---|
| E0 | 无 | Qwen3-VL-Instruct 直接画框 | 无 | 生成式定位基线 |
| E1 | 固定 `auroral vortex` | Grounding DINO | 无 | 基础开放词汇基线 |
| E2 | 人工专家固定描述 | Grounding DINO | 无 | 高质量静态 Prompt 基线 |
| E3 | 关键词检索+知识摘要 | Grounding DINO | 无 | 知识对照 |
| E4 | 视觉检索+知识摘要 | Grounding DINO | 无 | 视觉检索贡献 |
| E5 | 仅图像自适应描述 | Grounding DINO | 无 | 图像信息贡献 |
| E6 | 视觉检索+图像自适应描述 | Grounding DINO | 无 | 核心方法 |
| E7 | E6 | Grounding DINO | Qwen3-VL-Embedding | 完整方案 |
| E8 | 固定词或同一提示 | YOLO-World | 无 | 替代检测器对照 |
| E9（可选） | 不使用语料 | 监督 YOLO 检测器 | 无 | 有框标注性能参照，单列训练成本 |

**消融：** 原图 vs 局部图检索；平均 vs 最大 vs 聚类检索；正文 vs 图注；正例 vs 正负对比检索；一条 vs 多条描述；有无图像条件；有无 Embedding；不同候选裁剪边距与分辨率。

### 9.3 定位指标

- `Precision`, `Recall`, `F1`：给定固定 IoU/匹配条件下目标级指标；
- `AP@0.5`, `AP@0.5:0.95`：若边界有足够一致性；
- `proposal recall@K`：每图 K 个候选框是否覆盖真目标，作为检测头独立评价；
- `false positives / image` 与空图误报率；
- 小、中、大尺度分组的性能；
- 若标中心：中心距离误差（像素和相对图像对角线比例）；
- 推理时延、峰值显存和每张图 API/算力成本。

### 9.4 统计报告

以**事件为重采样单位**做 bootstrap 置信区间；不要将相关的连续帧当独立样本。报告每个方法的多事件平均及误差区间，必要时做配对检验；明确哪些比较是探索性的。不要只挑漂亮图片展示。

## 10. 工程目录与模块接口

建议项目目录（此处为规划，不表示这些代码已经创建）：

```text
aurora-vortex/
  configs/
    models.yaml
    experiment_e1.yaml
    experiment_e7.yaml
  data/
    references/
    raw_images/
    papers/
    annotations/
    splits/
  indexes/
  src/
    ingest_papers.py
    chunk_corpus.py
    embed_corpus.py
    retrieve_knowledge.py
    generate_descriptions.py
    grounding_candidates.py
    rerank_regions.py
    postprocess_boxes.py
    evaluate_retrieval.py
    evaluate_detection.py
    audit_leakage.py
  outputs/
    retrieved_evidence/
    descriptions/
    proposals/
    detections/
    figures/
  README.md
```

模块建议接口：

```python
retrieve(image_refs, corpus_index, top_k) -> list[Evidence]
generate(image, evidence) -> list[Description]
propose(image, descriptions, config) -> list[BoxCandidate]
rerank(image, boxes, descriptions, config) -> list[RankedBox]
postprocess(boxes, image_size, config) -> list[Detection]
evaluate(predictions, expert_annotations, config) -> Metrics
```

`Evidence` 至少包含来源、chunk ID、文本及检索分数；`Description` 包含文本及证据引用；`BoxCandidate` 包含原图像素坐标、来自哪个提示词及检测分数。各模块写结构化日志/JSONL，方便单独重跑，避免反复调用昂贵模型。

## 11. 从零开始的执行步骤（依赖顺序）

### 阶段 A：科学任务与数据（第 1–2 周）

1. 与领域专家确定涡旋判据、是否允许未知、包围框画法。
2. 选出 20–30 张确认的正例与同等数量的困难负例作**初期冒烟测试**；覆盖不同亮度和形态。
3. 为初期样本制作人工框，仅用于开发评价；单列最终独立测试事件。
4. 建立 `event_id` 和台站分组，不跨组切分。
5. 收集首批文献正文与图注；记录来源许可。

**交付物：** 标注规范 v1、数据清单、初期测试画廊、事件级 split。

### 阶段 B：确认候选检测是否可行（第 2–3 周）

6. 安装并固定本地 Grounding DINO 权重与依赖版本。
7. 对同一批图片分别输入 `auroral vortex` 和 3–5 条专家固定描述。
8. 目视核对边界框坐标还原、多个目标和空图行为。
9. 计算 proposal recall@K、每图框数、误报率。
10. 如果连候选都没有，先试更高分辨率、滑窗切块、多提示词、Qwen3-VL 直接 grounding 基线；不要先加 Embedding。

**决策门：** 若至少有一部分真实涡旋能稳定被提出，进入知识链路；否则先攻克候选生成，必要时调整总体方案。

### 阶段 C：视觉驱动语料检索（第 3–4 周）

11. 对论文与图注清洗、切分、加来源 ID。
12. 用固定版本 Qwen3-VL-Embedding 建立文本向量库。
13. 分别编码参考原图与涡旋局部裁剪图。
14. 实现关键词、平均相似度、最大相似度、聚类检索。
15. 由专家盲评一批 Top-K 片段，形成检索评价表。
16. 选择最有用且可追溯的检索方案，不将物理解释误作视觉描述。

**交付物：** 可重建的语料索引、检索脚本、相关性评价报告。

### 阶段 D：自适应描述（第 4–5 周）

17. 固定 Qwen3-VL-Instruct 版本和生成参数。
18. 实现 P0–P4 描述策略，保存每条描述及其引用。
19. 检查是否产生无依据的涡旋断言、未被文献支持的形态以及过长表达。
20. 将长分析转换为简短的可检测视觉短语，保留原始描述作为审计记录。
21. 各描述独立运行相同 Grounding DINO，比较候选召回和误报。

**交付物：** Prompt 版本、描述 JSONL、E1–E6 对照结果。

### 阶段 E：Embedding 重排序（第 5–6 周）

22. 缓存候选框与裁剪图，避免重复跑检测器。
23. 编码候选区域和自适应描述，形成区域 × 描述相似度矩阵。
24. 比较最大/平均/正负对比聚合；探索裁剪边距。
25. 在开发集校准两种分数及最终阈值，执行 NMS/去重。
26. 跑 E7 与 E6 配对评估，确认是否真正改善而非仅改变框数量。

**交付物：** 完整 E7 系统、可追溯 JSON 输出、消融表格。

### 阶段 F：最终验证与论文（第 7–9 周，按数据规模调整）

27. 冻结方法、模型、阈值和参数。
28. 一次性在独立事件/台站测试集上评估。
29. 按事件聚合统计置信区间；报告正例、困难负例、空图结果。
30. 分类分析失败：检索错误、描述幻觉、无候选框、重排序错误、标注歧义。
31. 撰写 Methods、Ablation、Generalization、Failure Analysis；提供环境、数据许可、代码和复现说明。

## 12. 常见失败诊断与应对

| 现象 | 可能原因 | 优先排查 |
|---|---|---|
| 检索到绿色天空而不是涡旋知识 | 全局背景主导 Embedding | 局部裁剪、负例对比、图注检索 |
| Qwen 每张图都说有涡旋 | 正例提示词导致确认偏差 | 空图、反证、无图描述对照 |
| 检测器完全不画框 | 通用预训练没有相应形态概念 | 固定短词、切块、直接 Qwen Grounding、候选上限 |
| 检测框很大且包围整段极光 | 模型只识别极光弧而非局部涡旋 | 更局部描述、切块、骨架候选法 |
| 重排序不提高效果 | Embedding 缺少局部形态辨别力或候选质量差 | proposal recall、困难负例、裁剪上下文 |
| 性能只在同一夜晚好 | 事件级泄漏 | 按事件/台站重新划分 |
| 指标高但专家不认可 | 模糊边界和错误匹配阈值 | 双专家一致性、不同 IoU 与中心点指标 |
| 多个模型推理太慢 | 冗余生成与重复编码 | 缓存语料和文本、批量区域编码、筛选候选 |

## 13. 进一步研究方向（在基础系统有效之后）

1. **知识与几何先验结合：** 从极光亮带提取骨架、脊线、弯曲和旋绕指标，为候选增加几何证据；验证是否能区分 vortex、fold、curl。相关工作已有骨架与折叠结构识别基础，不能简单宣称首创。
2. **时间一致性：** 输入连续帧，对候选做轨迹关联和稳定性过滤。将时间窗口用于识别只有运动中才明显的结构。
3. **少量标注+伪标签：** 用高置信候选和少量专家确认框微调检测器。明确这不是纯零样本方法。
4. **联合特征级检测：** 采用真正保留空间 Token 的视觉 backbone，将描述文本特征通过 cross-attention 融入检测 head，并设计弱监督/对比/框回归损失；这是后续方法创新，难度最高。
5. **物理意义评估：** 把像素检测框映射到标定后的观测几何坐标，研究涡旋发生时空分布；必须考虑相机投影、仰角、假设发光高度与误差传播。

## 14. 可复现性与科研伦理清单

- [ ] 明确模型权重许可证、论文语料许可和数据共享规则。
- [ ] 不把 Qwen 生成的描述当作独立真实标签。
- [ ] 保留原始图片、处理链、文献来源、Prompt、模型版本和随机种子。
- [ ] 测试集按事件隔离，调参只用开发集。
- [ ] 明确公开或不可公开的数据范围；若无法公开，考虑发布标注协议、代码和可公开子集。
- [ ] 记录成功与失败案例，不选择性展示。
- [ ] 实验结果以专家标注和外部数据验证，不能只靠模型自评。

## 15. 立即执行的第一周任务清单

- [ ] 定义：涡旋是否按旋绕中心、旋绕区域还是全结构画框？
- [ ] 选 20–30 张正例、20–30 张形似负例并人工核查。
- [ ] 按事件编号；划分开发与独立测试事件。
- [ ] 准备 5 个短文本提示词（含 `auroral vortex`、专家描述及几种形态相关表达）。
- [ ] 本地跑 Grounding DINO，先只看框是否覆盖目标。
- [ ] 保存原图+框可视化+JSON，并计算 proposal recall@K。
- [ ] 收集首批 20–50 篇相关论文/图注并建立来源表。
- [ ] 记录 GPU、显存、系统、模型下载与运行环境。

**一周结束的决策：** 如果 Grounding DINO 能以可接受的候选数量覆盖多数已标涡旋，就继续做知识检索和自适应描述。如果不能，优先修改候选生成算法，而不是把三个大模型全部堆上去。

## 16. 参考资料与实现入口

1. Qwen3-VL 官方仓库：<https://github.com/QwenLM/Qwen3-VL>
2. Qwen3-VL-Embedding 官方仓库：<https://github.com/QwenLM/Qwen3-VL-Embedding>
3. ms-swift 官方 Qwen3-VL 训练及 Grounding 数据格式：<https://swift.readthedocs.io/en/v3.10/BestPractices/Qwen3-VL-Best-Practice.html>
4. Grounding DINO 官方代码（ECCV 2024）：<https://github.com/IDEA-Research/GroundingDINO>
5. Grounding DINO Transformers 文档：<https://huggingface.co/docs/transformers/model_doc/grounding-dino>
6. Grounding DINO 原论文：<https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06319.pdf>
7. YOLO-World（CVPR 2024）：<https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_YOLO-World_Real-Time_Open-Vocabulary_Object_Detection_CVPR_2024_paper.html>
8. *Automatic Identification of Aurora Fold Structure in All-Sky Images*：<https://www.mdpi.com/2218-1997/9/2/79>
9. *Automatically Sketching Auroral Skeleton Structure in All-Sky Image for Measuring Aurora Arcs*：<https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2023JA031778>
10. *Automatic Recognition and Localization of Poleward Moving Auroral Forms From All-Sky Auroral Videos*：<https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2023EA002843>

## 17. 尚需研究者确认的六项决策

1. 数据是单张静态图，还是连续时间序列？观测站、波段与分辨率分别是什么？
2. 有多少确认的涡旋正例、困难负例和可用独立事件？
3. 已有标注为中心点、矩形框、分割掩膜还是仅图像级标签？
4. 涡旋定义是否必须依赖时间上的旋转/演化，或单帧几何旋绕就可以？
5. 可以使用怎样的硬件和计算预算（GPU 型号、显存、台数）？
6. 目标论文更偏空间物理应用、遥感方法，还是计算机视觉算法？

这些回答会决定最终的数据量、模型版本、训练策略和创新定位。当前文档建议以**零样本 Grounding DINO 候选召回试验**为实施起点，以**知识检索与自适应描述带来的可验证增益**作为第一阶段论文主线。
