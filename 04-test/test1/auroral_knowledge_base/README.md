# 极光涡旋定位：种子知识库

**最新人工标注结果：** [2,549 处截图的多标签图鉴](manual_shape_kb/index.html) · [10 个主形态与实图示例](manual_shape_kb/taxonomy.html) · [判读与匹配说明](manual_shape_kb/README.md)。采用你完成的 5,475 张人工标注，每个人工框均有文字 PNG 图卡、组合属性标签和相似案例。

**`image` 逐文件图鉴**见 [5,475 张照片的涡旋／非涡旋分类、裁剪和判读](full_image_kb/index.html) · [分类方案与统计](full_image_kb/README.md)。

**`image` 新增案例**见 [12 张涡旋形态图卡](image_vortex_additions/index.html) · [筛选与去重说明](image_vortex_additions/README.md)。

**当前检索扩库**见 [93 张图像卡与新增双语文献卡](expansion_03/README.md)。

**68 组实图参考包：** [图鉴](reference_pack_v1/index.html) · [首次给 Qwen 的文字与参考图](reference_pack_v1/startup_brief.md)。

**面向原始训练整图的新版：** [Aurora-tscam train/1 图像知识库](train1_image_kb/README.md) · [直接看 15 组整图和裁剪](train1_image_kb/index.html)。新版先读整图再定框，与下文的文献卡分开。

依据本地 113 张已框选图像建立；不修改现有标注，也不是对这批样本的物理分型鉴定。供人工固定知识卡、关键词检索和视觉检索三组预实验共用。**直接阅读请打开 [样本逐图对照与中文版知识卡](sample_evidence.md)**；`cards.jsonl` 供程序读取。

**多尺度背景扩库：** [采集结果、中文对照及用法](expansion_context.md)。可单独试用 [12 张背景卡](cards_context.jsonl)，机器抽取原料不直接加入模型知识库。

## 113 张逐图解释

- **[打开完整离线图鉴](image_atlas.html)**：每张都有无框线裁剪、原图链接、可见证据、保留判断和具体文献图号或章节，可按形态证据筛选。旧版 [8 张代表案例](sample_evidence.md) 仍保留前后帧对照和知识卡中文速查。
- **`image_evidence.jsonl`**：逐图知识库；路径相对于本目录，记录原图哈希、原图坐标、裁剪、图像观察和文献对照。只有 `review_status=winding` 的样本被标记为检索正例候选。其余状态不等于负类，也不自动否定原标注。
- **`image_observations.tsv`** 是可编辑的逐图审阅记录。更新文字后，运行 `python .\auroral_knowledge_base\build_image_atlas.py` 重新导出图鉴和 JSONL。图鉴沿用已有的 `vortex_samples` 裁剪，不生成新的标注框或重编码原图。
- 这 113 张全参与了本次审阅。若把图鉴中的裁剪、描述或选出的正例拿去做检索原型，涉及的观测事件应留在开发侧；此图鉴本身不能作为未经接触的测试集。

## 样本审阅

- 审阅了全部 113 张图和 113 个框的预览。图像均为 440×440，文件名覆盖 82 个日期（不等于 82 个独立事件）；框面积中位数占全图 2.02%，中间 50% 为 1.56%–2.77%。检索参考图建议同时保留局部裁剪和带少量上下文的版本，不能只用全图。
- 清晰绕卷参照：`c_N20081222G004050.jpg` 的局部结构呈可见旋绕；`c_N20060219G032140.jpg` 的卷曲显著、内部较亮。优先对照 Partamies 2001 和 Zhou 2025。
- 开口、钩状或重复弯折范围：如 `c_N20040204G034323.jpg`、`c_N20080214G050530.jpg`。优先对照 Haerendel & Partamies 2024 的钩状近螺旋例，以及 Wang 2023 的 fold 图例。它们是待复核的边界样本，不是已确认的负例。
- 低对比或结构不清：如 `c_N20081030G040310.jpg`。建议把像素证据不足与“明确无目标”分开，必要时回看相邻帧。
- 这 113 张都带 `c_`，且每张在 `image` 中都能找到同时间戳、不带此前缀的版本。所有文件名中的 `N<日期>G<时间>` 格式与黄河站公开记录一致，尺寸也一致，**但尚未比对原始数据和本地导出记录，不能据此确认站点或 `c_` 含义**。两版本应按同一观测归组，不能跨训练/测试。

## 入库来源

| 文献 | 精读位置与用途 |
|---|---|
| Partamies et al. (2001), *Statistical Study of Auroral Spirals*, JGR 106(A8), 15415–15428. [DOI](https://doi.org/10.1029/2000JA900172) · [全文](https://space.fmi.fi/~noora/Papers/2000ja900172.pdf) | §2.2、Plate 1–2：明确旋绕与普通折弯的区分；源文使用的 180° 是该调查的筛选条件，不设为本数据通用硬阈值。 |
| Haerendel & Partamies (2024), *On the Formation of Auroral Spirals*, JGR: Space Physics 129, e2024JA032413. [全文](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2024JA032413) | §4、图 1，以及后文图 5：钩状拐弯、近螺旋和后续螺旋；最适合训练“仅凭拐弯不能确诊”的判断。 |
| Zhou et al. (2025), *The Auroral Vortex and Rolling Magnetic Carpet*, GRL 52, e2025GL114714. [全文](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2025GL114714) | §2.2、图 2–4：全天空序列、多波段、卷曲核心和旋臂局部细节。只取可见形态，不从单张图推断物理机制。 |
| Wang, Fang & Li (2023), *Automatic Identification of Aurora Fold Structure in All-Sky Images*, Universe 9(2), 79. [DOI](https://doi.org/10.3390/universe9020079) · [全文](https://www.mdpi.com/2218-1997/9/2/79) | §2.3、§3.1、图 5(a)/7/8：小尺度弧折叠、相邻弧误报及镜头边缘畸变。原文使用黄河站 557.7 nm、440×440 预处理图，观测形式与本地样本接近。 |
| Wang et al. (2024), *Automatically Sketching Auroral Skeleton Structure in All-Sky Image for Measuring Aurora Arcs*, JGR: Space Physics, e2023JA031778. [全文](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2023JA031778) | §1、“边界不明确”的图 1(a)：应跟踪发光脊线而非亮斑外沿；用于描述和框选边界，不证明某一处必有涡旋。 |
| Nowada et al. (2023), *Auroral Morphological Changes to the Formation of Auroral Spiral During the Late Substorm Recovery Phase*, JGR: Space Physics, e2023JA031400. [全文](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2023JA031400) · [观测序列](https://doi.org/10.5281/zenodo.6552492) | 地面全天空图中的旋绕在卫星图里可只表现为亮斑；处理分辨率和视角差异，不把亮斑本身当成涡旋判据。 |
| Ivchenko et al. (2005), *Multispectral Observations of Auroral Rays and Curls*, GRL 32. [全文](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2005GL022650) | §1、§3、图 1(a)：同一组图里有典型 curls，也有 curls 与 folds 并存。特别适合核对折返、波状平行亮带和局部绕卷的区别。 |
| Li et al. (2024), *Mesoscale Auroral Curls in Antarctica*, GRL 51, e2023GL107889. [全文](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029%2F2023GL107889) | §2.1、图 1(a–b)：557.7 nm 全天空图中亮弧沿线多处呈扭卷外观。用于比较投影形态，不外推事件成因、波段响应或公里尺度。 |
| Trondsen & Cogger (1998), *A Survey of Small-Scale Spatially Periodic Distortions of Auroral Forms*, JGR 103(A5), 9405–9415. [DOI](https://doi.org/10.1029/98JA00619) · [作者学位论文第 10 章](https://aurora.unis.no/doc/Trondsen_Dissertation_1998.pdf) | §10.2、图 10.1 与 10.4：典型小尺度 curl 图例和寿命分布。稀疏相邻帧不能用来排除短时 curl；未把这个结论套成所有涡旋的寿命。 |

经典术语背景可参阅 [Hallinan & Davis 1970](https://doi.org/10.1016/0032-0633(70)90007-3) 和 [Davis & Hallinan 1976](https://doi.org/10.1029/JA081i022p03953)。[黄河站公开台账](https://zenodo.org/records/10464846) 用于核对命名、波段与数据来源，不用于定义涡旋。两篇同任务弱监督检测工作 [ACM 2021](https://doi.org/10.1145/3488933.3489042)、[IEEE 2025](https://doi.org/10.1109/LGRS.2024.3494815) 放在有关工作和基线组，未用其未核验的正文编写形态卡。

## 接入检索

- `cards.jsonl` 每行一条中英双语释义，不复制论文全文或图。优先为 `single_frame` 的 `text_en` 编码；`sequence_only` 留给序列复核，`protocol_only` 留给标注和评测设计。
- `evidence` 区分原文观察、原文研究流程以及由原文引出的工程提示。检索返回 `card_id`、DOI 和定位点；工程提示不是文献验证过的分类规则。
- 先对比同等提示预算的固定卡片与检索卡片，再决定是否扩库。不把图片文件名、论文事件的日期/站点作为检索文本。用于挑卡或检索原型的图像按观测事件留在开发侧，不能再当作盲测；与论文图例疑似重合的本地事件应先核查。
- 发现阶段尝试 OpenAlex + AnySearch，未返回可用记录（其中有 HTTP 429）；最终用出版社/作者机构页面和 DOI 核验，**未宣称完成双引擎交叉验证**。
