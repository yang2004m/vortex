# 科研 Agent 实验任务书：基于 Qwen3-VL-Embedding 的 ASI 极光涡旋跨模态相似度与多尺度 Patch 定位实验

## 1. 角色与总体目标

你是一名具备深度学习、多模态表征、计算机视觉、空间物理和科研实验设计能力的 AI Research Engineer。

你需要独立完成一套可复现的科研实验，包括数据检查、模型加载、图文 Embedding 提取、相似度计算、多尺度 Patch 定位、可视化、定量评估和实验报告。

本实验面向 SCI 高水平期刊研究，要求遵循严格的科研规范，不得虚构实验结果。

### 研究背景

我拥有地面全天空成像仪（All-Sky Imager，ASI）拍摄的极光图像，研究目标是在完整 ASI 图像中自动定位涡旋极光（Auroral Vortex），最终输出目标区域的矩形框。

已有资源：

1. 涡旋与非涡旋极光图像，具体数量需自动检查；

2. 一部分具有涡旋区域矩形框标注的图像；

3. `aurora_morphology_kb_v0.1.zip`，早期极光形态知识库；

4. `aurora_vortex_grounding_kb_v0.2.zip`，面向局部涡旋定位的形态知识库；

5. Qwen3-VL-Embedding 模型，可根据显存选择 2B 或 8B。

v0.2 知识库中包含视觉描述、定位指令、形态操作节点、困难负样本、标注审计及局部目标裁剪等内容。

请首先检查文件结构，不要假设所有原始 ASI 图像均包含在知识库压缩包内。

### 最终研究目标

研究以下三个问题：

**RQ1 — Cross-modal Discriminability**

Qwen3-VL-Embedding 能否区分真实涡旋极光区域与非涡旋极光区域？

**RQ2 — Patch-based Localization**

在不知道涡旋目标位置的情况下，能否通过多尺度 Patch 与科学文本的相似度，自动定位涡旋所在区域？

**RQ3 — Scientific Knowledge Contribution**

相比简单的人工提示词，专业极光形态学知识库能否改善局部语义匹配与涡旋定位性能？

本阶段不进行模型微调，先验证预训练 Embedding 模型的零样本能力。

---

# 2. 实验原则

必须遵守以下原则：

1. 所有实验使用实际数据和真实模型输出。

2. 不得使用随机生成的向量冒充真实 Embedding。

3. 不得虚构相似度、Accuracy、AUC、Recall 或 IoU。

4. 推理阶段不能使用真实目标框筛选 Patch。

5. 真实框仅用于独立的诊断实验和最终评价。

6. 文本库需保留来源、类别及文本 ID。

7. 所有模型和预处理参数必须记录。

8. 采用固定随机种子，并保存运行环境。

9. 所有中间结果必须缓存，避免重复编码。

10. 如果某项实验因缺少数据无法执行，必须明确说明，不得用模拟结果代替。

优先完成可靠的小规模实验，再扩展至完整数据集。

---

# 3. 第一阶段：数据和环境自动审计

## 3.1 检查运行环境

自动检查：

- Python 版本；

- PyTorch 版本；

- CUDA 可用性；

- GPU 型号；

- 可用显存；

- Transformers 版本；

- Qwen3-VL-Embedding 相关依赖；

- PIL、OpenCV、NumPy、Pandas、Scikit-learn、Matplotlib 等依赖。

优先使用官方 Qwen3-VL-Embedding 仓库和 Hugging Face 模型说明中的推理方法。

官方资源：

- https://github.com/QwenLM/Qwen3-VL-Embedding

- https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B

- https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B

禁止在未确认兼容性的情况下自行猜测模型 API。

如运行环境支持，首先使用 Qwen3-VL-Embedding-2B 完成全部实验，再使用 8B 复现关键结果。

如果 GPU 资源不足，应采用合理的批处理和显存优化策略，并明确记录。

## 3.2 检查数据文件

自动扫描用户提供的数据目录和知识库压缩包，识别：

- 完整 ASI 图像；

- 涡旋正样本；

- 非涡旋负样本；

- 人工标注目标框；

- 裁剪后的涡旋目标；

- 上下文裁剪；

- 文本知识库；

- 图像和文本之间的关联信息。

重点读取 v0.2 中的：

- `embedding_visual_descriptions.csv`

- `grounding_instructions.csv`

- `morphology_operational_nodes.csv`

- `image_annotation_audit.csv`

- `targets_coco_partial.json`

实际文件位置以解压后的目录为准。

## 3.3 数据完整性检查

检查：

1. 图片能否正常解码；

2. 图片尺寸和通道数；

3. 是否存在重复图像；

4. 是否存在相邻帧或同一事件数据；

5. 标注框是否超出图像范围；

6. 坐标格式是否一致；

7. 裁剪目标与原图是否能够对应；

8. 一张图片是否包含多个涡旋；

9. 是否存在未标注但可见的涡旋；

10. 正负样本是否具有可靠标签。

对于灰度 ASI 图像，可以复制灰度通道形成三通道输入，但不能改变科学图像的语义内容。

如果进行对比度增强、归一化或背景处理，必须记录并保留未经增强的实验基线。

如果只有局部目标裁剪而没有完整图像，应先完成局部匹配实验，明确标记整图和自由定位实验无法执行，不得反向拼接虚假的完整 ASI 图像。

输出：

`data_audit_report.md`

---

# 4. 第二阶段：文本知识库构建与实验分组

从 v0.2 中读取英文视觉形态描述。

不得把 `grounding_instructions` 直接与 `embedding_visual_descriptions` 混成同一个实验组，因为两者具有不同功能。

## 4.1 构建四种文本策略

### T0：Minimal Prompt Baseline

人工设计少量简单的英文描述。

正类示例：

"A localized auroral vortex with a clearly visible spiral or curled structure."

负类示例：

"A non-vortical auroral arc with no localized spiral or winding structure."

可以增加少量平衡的类别描述，但保持文本简洁。

### T1：v0.1 Morphological Knowledge

读取 v0.1 中经过筛选的核心形态文本。

仅将具有明确正负形态含义的描述用于二分类相似度。

歧义文本单独保存，不得强行赋予正负类别。

### T2：v0.2 Positive Visual Descriptions

从 v0.2 读取所有 `positive_region` 类型的视觉描述。

此组重点研究专业形态描述是否能够激活涡旋区域。

### T3：v0.2 Contrastive Morphological Knowledge

使用：

- `positive_region`

- `hard_negative_region`

同时计算正向与困难负样本相似度，形成判别式区域评分。

保持其它变量与 T2 一致。

## 4.2 文本平衡控制

由于正负文本数量可能不同，需要增加对照实验：

- 原始文本数量；

- 正负文本数量平衡；

- 类别原型；

- Top-K 聚合；

- 最大相似度聚合。

不得因为某类描述更多，就将最大相似度的提高直接解释为更强的语义能力。

## 4.3 文本编码要求

通过官方 Qwen3-VL-Embedding 推理接口编码文本。

注意：

- 图像和文本使用兼容的编码空间；

- 使用官方推荐的输入处理方式；

- 根据官方示例设置任务指令；

- 固定模型版本和任务指令；

- 对向量进行 L2 归一化；

- 缓存文本向量；

- 不混合不同模型版本得到的向量。

保存：

- `text_embeddings.npy`

- `text_metadata.csv`

- `text_groups.json`

并记录各组文本对应的 ID。

---

# 5. 第三阶段：整图相似度实验

实验名称：

**Experiment E1 — Whole-Image Cross-Modal Similarity**

## 5.1 实验目的

研究完整 ASI 图像的语义向量是否能够区分涡旋和非涡旋。

## 5.2 输入

- 完整涡旋 ASI 图像；

- 完整非涡旋 ASI 图像；

- T0、T1、T2、T3 文本库。

## 5.3 计算方法

对于图像 I 和文本 t：

[  
s(I,t)=\frac{E_I(I)\cdot E_T(t)}{|E_I(I)||E_T(t)|}  
]

分别计算：

- 涡旋文本最高相似度；

- 非涡旋文本最高相似度；

- 正负相似度差；

- Top-K 聚合分数；

- 类别原型相似度。

默认判别分数：

[  
D(I)=S_V(I)-S_N(I)  
]

其中：

[  
S_V(I)=\operatorname{Agg}_{t\in T_V}s(I,t)  
]

[  
S_N(I)=\operatorname{Agg}_{t\in T_N}s(I,t)  
]

比较不同文本策略下的结果。

## 5.4 输出

生成：

- 正负样本相似度分布；

- 图像 × 文本相似度热力图；

- 各组 ROC 曲线；

- PR 曲线；

- 分类混淆矩阵；

- 不同文本策略的性能表。

主要指标：

- ROC-AUC

- PR-AUC

- Balanced Accuracy

- F1

- Sensitivity

- Specificity

阈值必须使用验证集选择，再在独立测试集评价。

如果缺少可靠负样本，则只报告正样本的描述性相似度，不得计算虚假的二分类指标。

---

# 6. 第四阶段：人工目标框裁剪相似度实验

实验名称：

**Experiment E2 — Ground-Truth Region Similarity**

## 6.1 实验目的

验证 Qwen3-VL-Embedding 在看到真实涡旋局部区域时，是否能识别相关的形态语义。

这是一项诊断实验，不是自动定位实验。

## 6.2 输入

对具有人工目标框的图片：

1. 读取真实框；

2. 裁剪框内区域；

3. 将裁剪结果作为图像输入；

4. 与文本库计算相似度。

另外构建三种上下文裁剪：

- 原始目标框；

- 目标框周围适度扩展的区域；

- 包含更大极光弧背景的上下文区域。

建议测试扩展系数：

1.0、1.25、1.5、2.0。

以框中心为基准扩展，并裁剪到图像边界。

## 6.3 关键实验

比较：

[  
D(I_{\mathrm{full}})  
]

与：

[  
D(I_{\mathrm{target}})  
]

以及：

[  
D(I_{\mathrm{context}})  
]

研究涡旋结构在局部区域是否比完整图像更容易被模型捕捉。

注意：不能预先假设局部裁剪的相似度一定更高。图像裁剪改变了视觉语境及模型输入分布，结果需要实际验证。

## 6.4 负样本设计

优先使用经人工确认的非涡旋区域裁剪，包括：

- Smooth auroral arcs

- Curved arcs without winding

- Wavy arcs

- Crossing auroral arcs

- Overlapping arcs

- Bright diffuse regions

不能将正样本图片中所有未标注区域自动视为非涡旋。

## 6.5 输出

- `target_crop_similarity.csv`

- `context_crop_similarity.csv`

- `target_vs_full_comparison.csv`

- 相似度分布图；

- 裁剪尺度对比曲线；

- 最容易混淆的正负样本图集。

回答：

**Does localized cropping improve the semantic discriminability of auroral vortex structures?**

---

# 7. 第五阶段：多尺度 Patch 滑动窗口定位

实验名称：

**Experiment E3 — Zero-Shot Multi-Scale Patch Localization**

这是本实验最重要的部分。

## 7.1 核心要求

推理过程中：

- 不允许读取真实目标框决定窗口位置；

- 不允许只在目标框附近搜索；

- 不允许用真实框筛选高分候选区域；

- 不允许以人工目标裁剪代替滑窗定位。

必须从完整图像自动生成候选 Patch。

## 7.2 多尺度配置

以 440×440 图像为初始参考，采用：

| Patch Size | Stride | Overlap |
| ---------- | ------ | ------- |
| 64×64      | 32     | 50%     |
| 110×110    | 55     | 50%     |
| 176×176    | 88     | 50%     |

对于其它分辨率的图像，提供两种模式：

1. 按比例缩放尺寸；

2. 使用固定像素尺度。

必须将预测窗口坐标映射回原始图像坐标。

在靠近边界的位置补充窗口，确保完整覆盖有效观测区域。

建议利用全天空相机的有效圆形视场掩码过滤纯黑背景区域，但不能因为某 Patch 只部分位于有效视场，就简单排除其内部可能存在的涡旋。

有效视场检测方法及阈值需要记录。

## 7.3 Patch 编码

对于每张图像：

1. 根据尺度生成滑动窗口；

2. 保存每个 Patch 的位置；

3. 批量输入 Qwen3-VL-Embedding；

4. 提取并归一化图像向量；

5. 计算与各组文本的相似度；

6. 保存完整 Patch × Text 相似度矩阵。

每条 Patch 记录必须包含：

- `image_id`

- `patch_id`

- `patch_size`

- `stride`

- `xmin`

- `ymin`

- `xmax`

- `ymax`

- `positive_similarity`

- `negative_similarity`

- `contrastive_score`

- `best_matching_text_id`

保存所有 Patch 特征，不能只保存 Top-1。

## 7.4 区域评分

至少比较三种方式：

**Method A — Positive-only**

[  
D_A(P)=\max_{t\in T_V}s(P,t)  
]

**Method B — Contrastive**

\max_{t\in T_N}s(P,t)  
]

**Method C — Prototype-based**

先对同类文本向量求平均并重新归一化，再计算：

\cos(E(P),c_N)  
]

其中：

[  
c_V=\operatorname{Normalize}  
\left(\frac{1}{|T_V|}\sum_{t\in T_V}E(t)\right)  
]

负类原型同理。

另外增加 Top-K 平均聚合进行消融研究。

## 7.5 相似度热力图

将每个 Patch 的评分映射回完整图像坐标。

对于重叠区域，使用：

- 平均聚合；

- 最大值聚合；

并比较两种方式。

同时记录每个像素被多少个 Patch 覆盖，避免由于覆盖数量不同形成虚假的热力响应差异。

生成：

1. 原始 ASI 图片；

2. Positive-only Heatmap；

3. Contrastive Heatmap；

4. Prototype Heatmap；

5. 原始图与热力图叠加；

6. 人工真实目标框；

7. Top-K 高分候选框。

所有热力图应使用统一的可比较颜色范围，必要时同时提供原始相似度与标准化显示版本，防止逐张归一化造成视觉误导。

## 7.6 目标框生成

从 Patch 评分中选择候选区域：

1. 按相似度排序；

2. 采用验证集确定的阈值；

3. 使用非极大值抑制（NMS）；

4. 保留 Top-K 候选框；

5. 输出最终预测位置。

注意：Patch 原始框属于固定尺度候选区域，其边界未必紧贴涡旋。因此需要区分“候选区域定位”与“精确目标框回归”。

第一阶段不允许利用真实框修正候选窗口。

可以增加一个不使用真实框的纯相似度区域合并方法作为可选实验，但必须独立报告，不能与基础 Patch 方法混淆。

---

# 8. 第六阶段：Patch + 上下文实验

实验名称：

**Experiment E4 — Context-Aware Patch Matching**

## 8.1 研究动机

涡旋极光可能只是长极光弧中的一个局部结构。

如果 Patch 过小，可能丢失螺旋臂的完整走向；如果 Patch 过大，则可能受到非相关极光背景影响。

因此测试：

1. 仅局部 Patch；

2. 包含扩展上下文的 Patch；

3. 局部与上下文相似度融合。

## 8.2 实验方法

对相同候选 Patch，在不使用真实框的情况下按固定比例生成扩展区域。

设置：

[  
D_{\mathrm{fusion}}(P)=  
\alpha D(P)+(1-\alpha)D(P_{\mathrm{context}})  
]

测试：

[  
\alpha\in{0,0.25,0.5,0.75,1}  
]

必须在验证集上选取参数，不能用测试集寻找最优值。

## 8.3 输出

分析：

- 是否存在最佳上下文范围；

- 小尺度 Curl 是否更依赖局部输入；

- 大尺度 Spiral 是否更依赖较大的上下文；

- 上下文融合能否减少弯曲弧造成的误检。

---

# 9. 第七阶段：定量定位评价

## 9.1 评价前提

必须首先审查标注的完整性：

- 是否所有可见涡旋均已标注；

- 是否存在多涡旋图片；

- 是否具有可靠的非涡旋测试图片；

- 不同标注者是否对目标边界有一致理解。

如果标注不完整，不能将未标注的潜在涡旋区域直接当作背景真负样本。

## 9.2 主要指标

至少计算：

### Recall@K

一张图片前 K 个候选区域中，是否存在一个候选框与真实目标框的 IoU 达到指定阈值。

测试：

- Recall@1

- Recall@3

- Recall@5

并报告 IoU 阈值，例如 0.3、0.5。

对于多目标图片，还需额外计算目标实例级召回率，避免一张图只找到一个涡旋就被视为全部检测成功。

### Pointing Game

使用最高响应候选区域的中心点，评价其是否落在人工标注涡旋框内部。

明确该指标是粗定位指标，不能替代 IoU。

### Intersection over Union

[  
IoU=\frac{|B_{\mathrm{pred}}\cap B_{\mathrm{gt}}|}  
{|B_{\mathrm{pred}}\cup B_{\mathrm{gt}}|}  
]

### AP50 与 mAP50-95

只有在测试集包含完整目标标注、有效负样本、预测框及跨图可比较的检测置信分数时，才进行正式 AP 计算。

如果条件不满足，应明确说明，而不是输出不可信的 mAP。

## 9.3 评价分组

分别报告：

- 全部可评价图片；

- 大尺度 Spiral；

- 小尺度 Curl；

- 复杂 Fold 或歧义结构；

- 视场中心区域；

- 视场边缘区域；

- 易混淆的非涡旋结构。

如果缺少可靠子类标签，则先只报告能够确认的分组，不得推断未标注的 Spiral/Curl 类型。

---

# 10. 第八阶段：消融实验

必须保持模型、图像输入、候选窗口和评估集合一致。

执行以下对照：

| ID  | 文本方案           | 图像输入          | 研究目的         |
| --- | ------------------ | ----------------- | ---------------- |
| A0  | Minimal Prompt     | Full Image        | 简单整图基线     |
| A1  | v0.1               | Full Image        | 旧知识库整图匹配 |
| A2  | v0.2               | Full Image        | 新知识库整图匹配 |
| B0  | Minimal Prompt     | Target Crop       | 简单局部匹配     |
| B1  | v0.2               | Target Crop       | 专业知识局部匹配 |
| C0  | Minimal Prompt     | Multi-scale Patch | 零样本定位基线   |
| C1  | v0.1               | Multi-scale Patch | 旧知识库定位     |
| C2  | v0.2 Positive-only | Multi-scale Patch | 正向形态知识定位 |
| C3  | v0.2 Contrastive   | Multi-scale Patch | 正负判别式定位   |
| C4  | v0.2 Prototype     | Multi-scale Patch | 原型匹配定位     |
| D0  | v0.2 Contrastive   | Patch + Context   | 上下文融合       |

额外进行：

- 单尺度 vs 多尺度；

- 最大相似度 vs Top-K；

- 原始文本数量 vs 平衡文本数量；

- 原图 vs 统一图像增强；

- 2B vs 8B（资源允许时）。

所有实验都必须使用统一的测试集。

---

# 11. 第九阶段：统计分析与科研可靠性

必须完成：

1. 各实验组的平均表现；

2. 按独立观测事件进行统计；

3. 95% 置信区间；

4. 同一测试集上方法间的配对比较；

5. 失败案例分析。

如果存在连续 ASI 帧，应按观测事件或日期分组，避免高度相关的相邻帧被错误当作独立样本。

建议采用事件级 Bootstrap 估计置信区间。

不要只比较单次运行的 AP 数字，要考察差异是否稳定。

必须分析下列失败情况：

- 平滑弧被误认为涡旋；

- 极光交叉区域产生高相似度；

- 高亮区域被误识别为目标；

- Patch 截断螺旋结构；

- 涡旋尺度超过窗口；

- 鱼眼投影导致形态扭曲；

- 真实涡旋响应低于背景区域。

对失败案例保存原图、预测区域、真实框和最高匹配文本。

---

# 12. 第十阶段：项目目录与输出文件

建立以下目录：

```
aurora_qwen_embedding_study/├── config/│   ├── config.yaml│   └── environment.txt│├── data/│   ├── raw_images/│   ├── annotations/│   ├── texts/│   └── splits/│├── src/│   ├── audit_data.py│   ├── load_qwen_embedding.py│   ├── encode_texts.py│   ├── encode_images.py│   ├── generate_patches.py│   ├── compute_similarity.py│   ├── generate_heatmaps.py│   ├── generate_predictions.py│   ├── evaluate_localization.py│   ├── statistical_analysis.py│   └── utils.py│├── embeddings/│   ├── text/│   ├── full_images/│   ├── target_crops/│   └── patches/│├── results/│   ├── E1_full_image/│   ├── E2_target_crop/│   ├── E3_patch_localization/│   ├── E4_context/│   └── ablation/│├── figures/│   ├── similarity_matrices/│   ├── score_distributions/│   ├── patch_heatmaps/│   ├── predicted_boxes/│   ├── failure_cases/│   └── paper_figures/│├── reports/│   ├── data_audit_report.md│   ├── experiment_results.md│   ├── ablation_report.md│   └── research_findings.md│├── requirements.txt├── README.md└── run_all.py
```

所有程序必须提供命令行运行方式，避免只能在单个 Notebook 中执行。

需要支持断点恢复和已生成 Embedding 的缓存复用。

不得修改原始数据文件。

---

# 13. 必须生成的科研图表

最终至少生成以下图表：

**Figure 1 — Experimental Framework**

整图、真实框裁剪、多尺度 Patch 和科学文本库的整体实验结构。

**Figure 2 — Cross-Modal Similarity Matrix**

涡旋、非涡旋图像与各类形态描述之间的相似度矩阵。

**Figure 3 — Full Image vs Target Crop**

整图和真实涡旋裁剪区域的相似度分布对比。

**Figure 4 — Multi-Scale Patch Similarity Maps**

同一张 ASI 图像在不同 Patch 尺度下的响应热力图。

**Figure 5 — Localization Visualization**

原图、真实框、相似度热力图、Top-K 预测框的可视化对比。

**Figure 6 — Text Knowledge Ablation**

Minimal、v0.1、v0.2 正向描述、v0.2 判别式描述的性能比较。

**Figure 7 — Failure Case Analysis**

典型误检、漏检以及边界不准确案例。

图表应使用论文级分辨率，统一字体、坐标、单位及图例，并导出 PNG 和 PDF 格式。

图中所有数值都必须来自真实实验。

---

# 14. 必须生成的结果表格

**Table 1 — Dataset Statistics**

数据集规模、站点、观测事件、正负样本、标注完整性。

**Table 2 — Whole-Image Similarity Results**

不同文本策略下的整图分类效果。

**Table 3 — Target Crop Matching Results**

不同裁剪范围下的形态语义可分性。

**Table 4 — Zero-Shot Patch Localization**

不同文本库、评分方法和 Patch 尺度的定位效果。

**Table 5 — Ablation Study**

知识库、负样本、上下文、尺度选择的独立贡献。

**Table 6 — Computational Cost**

模型参数规模、Embedding 维度、GPU 显存、编码时间、单图推理时间。

运行时间必须在真实设备上测量。

---

# 15. 最终科研报告

生成：

`reports/research_findings.md`

报告需要用中文撰写，包含：

## 15.1 实验配置

列出模型版本、硬件、数据、文本库、预处理和评价协议。

## 15.2 核心结果

分别回答 RQ1、RQ2、RQ3。

## 15.3 关键发现

分析：

- Qwen3-VL-Embedding 是否能感知极光涡旋；

- 局部裁剪是否优于整图；

- 哪种 Patch 尺度最有效；

- 专业文本库是否提供增益；

- 负样本描述是否提高定位能力；

- 模型是否存在明显的图像背景偏好。

## 15.4 实验局限

明确列出：

- 数据规模；

- 标签噪声；

- 缺失目标；

- 图像成像条件；

- 跨站点泛化不足；

- 文本库科学核验不足；

- Patch 搜索计算代价。

## 15.5 下一阶段模型创新建议

根据实际结果，而不是预设结论，判断下一阶段适合研究哪一种方向：

A. 科学知识引导的弱监督定位；

B. 几何结构约束的涡旋检测；

C. 跨模态局部特征学习；

D. ASI 时空涡旋定位与跟踪；

E. 其它有实验依据的研究方向。

需要对创新价值、技术风险和所需新增实验进行分析。

---

# 16. Agent 执行顺序

请按以下阶段实施：

**Phase 1：数据检查**

确认所有路径、图像、标注和文本是否可用，修正可明确判定的格式问题。

**Phase 2：模型验证**

加载官方 Qwen3-VL-Embedding，用少量图像和文本验证编码接口、输出维度与余弦相似度计算。

**Phase 3：局部可分性测试**

优先运行 E2，判断真实涡旋区域是否能够与正向描述有效匹配。

**Phase 4：整图匹配**

运行 E1，观察完整图像语义是否受到背景干扰。

**Phase 5：多尺度 Patch 定位**

运行 E3，生成完整 Patch 相似度结果和热力图。

**Phase 6：上下文与消融**

运行 E4 和各文本策略对照。

**Phase 7：定量评价**

计算有数据支持的有效指标，完成统计分析。

**Phase 8：科研报告**

生成完整结果表格、论文图像和研究结论。

每个阶段完成后保存结果与日志。

如需执行大量模型推理，先运行小规模 Smoke Test，确认数值正常，再扩展至全量数据。

不要在代码尚未运行时声称实验完成。

---

# 17. 实验完成标准

只有同时满足以下要求，才能报告相应实验已经完成：

1. 实际加载并运行 Qwen3-VL-Embedding；

2. 成功提取真实图像和文本向量；

3. 生成可追溯的相似度数据；

4. 完成至少一组真实图像与文本知识库的比较；

5. 若完整原图和标注齐备，完成无真实框参与推理的 Patch 定位；

6. 输出可视化和有效的定量指标；

7. 完成不同文本策略的对照；

8. 保存配置、代码、日志与结果；

9. 明确所有未完成项目和原因；

10. 最终给出基于真实证据的科研判断。

**特别强调：**

这不是让你写一份研究计划，而是让你实际实现并执行实验。

不要省略关键对照，不要编造数据，不要用真实框辅助自由定位，不要把局部裁剪分类性能当作检测性能。

请从运行环境审计和文件读取开始，自主完成所有具备条件的实验，并生成实际文件与结果报告。
