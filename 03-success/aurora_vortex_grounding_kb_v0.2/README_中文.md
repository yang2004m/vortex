# Auroral Vortex Grounding Knowledge Base v0.2

本版是面向局部目标框定位的**候选设计版**，不是经过专家验收或性能验证的科学基准。依据用户对v0.1的评估，将重点改为局部连通、折回、中心关系、实例分离、边界与拒判。英文实验描述附中文对照。

## 实际交付

- `v01_text_review_all80.csv`：逐条审核原80条文本，记录保留／排除、角色调整及中文原因。审核人为LLM，不冒充领域专家。
- `curated_v01_core40.csv`：精选40条候选，保留原始文本和溯源；普通arc/diffuse改为context，H仍为条件负原型。
- `morphology_operational_nodes.csv`：32个不同操作维度：12个局部正形态、8个困难负原型、4个边界规则、4个背景节点、4个歧义／拒判节点。
- `embedding_visual_descriptions.csv`：32条纯视觉区域描述，供裁剪图文相似度探索。其中包含背景及拒判描述，不可全部当作二分类原型。
- `grounding_instructions.csv`：32条指令式定位／审阅文本，单独保存；不能默认其与纯描述有相同Embedding行为。
- `grounding_texts_all.csv/.jsonl`：两种文本类型合计64条，逐条附中文和外键。它们是32个节点的两种接口，不是64条独立科学证据。
- `hard_negative_candidates.csv`：8个易混淆的条件负例原型。全部`negative_status=unknown`、`image_verified=false`。
- `boundary_guidance.csv`：4条框范围规则，属于待确认的标注协议，不是论文作者给出的标准框规范。
- v0.1的文献表、原知识表、审计表、时序／物理表原样保留；该目录不重复分发整个原始文献缓存，缓存仍在`../aurora_morphology_kb/sources`。

## 证据边界

32个节点是**操作性拆分**，没有达到“30–50个独立文献形态事实”的目标。本次新增独立科学事实为0。基础证据仍来自v0.1的8条具体知识；操作节点实际依赖其中7条。所有新增节点均标记`independent_literature_fact=false`、`needs_manual_review=true`。例如多目标分框、框内包含暗中心、被遮挡时拒判，是实验设计选择，不能伪装为新文献发现。

此次先完成结构修订、逐条文本筛选和真实数据接入，没有为了达到150–250条或80–120条数量建议扩写同义句。要完成科学证据升级，仍需补充独立论文正文／图注并由领域专家核验。

## 区域与标签

`grounding_role`取`positive_region`、`hard_negative_region`、`context`或`boundary_guidance`。U节点为context，`candidate_polarity=ambiguous`；折叠没有自动变为涡旋。

`candidate_polarity`表示文本设计的倾向，不是某幅真实图像的标签。`negative_status`针对实际区域只能在人工审阅后从unknown转为clear_negative或hard_negative。图像中有arc/diffuse、裁剪范围没有目标、或目标之外的区域，都不足以自动确认阴性。

新增的`image_verified`、`expert_verified`和`scientific_validation`必须与原有`verified`区分。精简40条中的`verified`沿用v0.1文本与来源核对状态，不代表通过v0.2定位审核。

## 已接入真实图像

数据根目录：`D:/success/data/真实图片与人工框_150张_20261111`。原始文件未修改。统一记录的坐标为连续原图`xyxy`。

- 150张图像（原100、新50），150个不同SHA256；150个已给定框坐标有效。
- 原图和原标注文件SHA、尺寸、图像解码检查全部通过。
- 150条记录都有人为确认标记，但均未提供形态子类，均未确认整图目标是否标全。
- 原始来源是人工选择／修改模型候选框，不能称为独立盲测真值。
- 未将原始label=1自动解释为Spiral/Curl，未把框外区域当负样本。

`image_annotation_audit.csv`包含上述核对及空白人工复核列。请补填reviewer_morphology、reviewer_geometry、reviewer_box_extent、reviewer_negative_status及reviewer_name；event_group和split暂不分配，避免把未识别的同事件近邻帧混入训练和测试。

`targets_coco_partial.json`仅转换坐标：类别为“人工确认目标，具体形态未指定”。尽管语法类似COCO，**不能把它当完整COCO检测真值直接计算AP**。

`target_crops`与`context_crops`分别是150个目标裁剪及150个周边裁剪。整数裁剪边界向外取整，context在框的四侧各扩展半个框宽／高并裁至图像边界。它们是图像派生文件，不是新增标注。按GT生成的裁剪用于文本对齐审阅或oracle表征诊断，不能用来报告自由定位性能。

`annotation_contact_sheet.jpg`为12张确定性抽样的带框预览。LLM可视检查仅发现可能的折返／波状／亮带差异，尚未给全体实例分配形态或修改框。抽样检查不等于完整领域专家审核。

## 公平实验协议

1. 先约定“原框任务”与“局部卷绕任务”是否相同。两种语义不同，不可用新协议悄悄改写已有真值。补充独立审阅记录，并保留原框。
2. 先做已知目标裁剪的文本对齐审阅，重点检验P08钩形是否充分、fold边界、弧线交叉和波状干扰。不要让LLM仅凭名称填图像真值。
3. 自由定位实验必须使用不依赖GT框的相同滑窗／候选集合。三个对照为通用短词、v0.1、v0.2纯视觉文本；指令式文本单独作为消融组。
4. 各组固定图像预处理、模型版本、文本数量、候选窗、候选分数融合、NMS和调参预算。按node/parent知识分组聚合，避免同义文本数量改变类别权重。
5. 使用事件级分组划分，先确认不同批次是否存在近邻帧；150张无相同哈希不等于统计独立。测试集上不能选择文本、阈值或框范围规则。
6. 当前可以报告已知人工目标的top1 IoU及top1/top5命中率，名称必须注明known-target；不能把它写成完整检测召回率。未标全区域中的预测是否为假阳性尚不可判定。
7. 只有补齐穷尽标注、明确负例并建立独立测试集后，才计算检测AP、精确率及召回率；稳定提升需按事件重采样报告不确定性，不能承诺论文等级。

## 加载与评估

```python
import pandas as pd
df = pd.read_csv('embedding_visual_descriptions.csv', encoding='utf-8-sig')
positive = df[df.grounding_role == 'positive_region']
negative_prototypes = df[df.grounding_role == 'hard_negative_region']
text_inputs = positive.description.tolist()
```

`score_predictions.py`接收预测JSON列表，每条为`image_id`、原图`box_xyxy`和`score`，输出已知目标IoU与top-k命中率；缺失预测按0计，未知ID、非法框或越界框报错。它不输出AP，不推断未标注目标为假阳性。

```powershell
python score_predictions.py --annotations "D:/success/data/真实图片与人工框_150张_20261111/annotations.json" --predictions predictions.json --output known_target_metrics.json
```

本版只实际运行了图像与标注审核、裁剪导出、文本一致性检查和评估器合成单元检查，**尚未运行Qwen模型或新旧库性能对比**。评估器测试值不是模型结果。文本仍需形态证据补强与专家审核。
