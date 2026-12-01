# 算法与代码对照

## 1. 双 Qwen 推理

![双 Qwen 涡旋定位流程](figures/flow_overall.png)

图 1 中的首轮查询是待测图块，实际送入定位模型的视图可再带同一原图。Instruct 输出当前图块的框和英文短语。DINO 使用该短语生成第二组候选。短语为空或格式无效时，DINO 使用配置内的固定短语，日志记录当次实际输入。第二轮查询是合并候选的紧裁剪和宽裁剪，Instruct 在这组图上复核。入口见 [pipeline.py](pipeline.py)，可编辑图见 [SVG](figures/flow_overall.svg)。

## 2. 窗口调度与分角色检索

![分角色多模态检索](figures/flow_retrieval.png)

窗口宽高是原图对应边长与尺度的乘积。各轴用重叠步长滑动，末端贴到图像边界。每个尺度先保留一个靠近中心的窗口，其余按正例库的最高检索得分选窗，同时扣除与已选同尺度窗口的最大 IoU 乘以 0.35。覆盖所有像素是初始切块的性质，预算筛选后的窗口是其中一个子集。见 [geometry.py](geometry.py) 和 [candidates.py](candidates.py)。

查询与案例紧图、宽图分别编码，向量融合为 $\mathrm{normalize}(0.7e_t + 0.3e_w)$。文字卡直接编码。对形态正例、判别文献及背景文本计算适配空间的余弦。对易混折返以及配置启用时的背景图计算冻结空间的余弦。每个角色独立排序和取配额；首次运行无适配权重时，两空间使用相同基础向量。背景文献与真实外观反例可以从不同的池返回。见 [knowledge.py](knowledge.py) 和 [图 2 SVG](figures/flow_retrieval.svg)。

索引指纹由图文卡内容、裁剪哈希、编码器配置、适配器和投影权重生成。结果先按原图哈希、日期、已知事件及训练日期白名单过滤。未知事件不能靠图像向量判断，正式划分应提前核实观测身份。

## 3. 原图坐标、排序与复核

![坐标还原与候选复核](figures/flow_candidates.png)

Instruct 的局部横坐标 $q_x$ 变换为 $x_0+wq_x/1000$，纵轴同理。DINO 的中心宽高框先变换到切块像素坐标，再加相同的偏移。输出统一使用半开像素边界。倒置、空框和越界的 Qwen 归一化坐标会记录在定位日志中。 [Qwen3-VL 坐标约定](https://arxiv.org/html/2511.21631)

每个 DINO 窗口先在按分数排列的查询中去重并取前 K。原图合并时，分支内名次为 $r$ 的候选优先级为 $(1-\lambda a)/r$，其中 $a$ 是框占原图的面积比例。合并相近框后保留全部来源，两条分支同时支持时加 0.10，同源重复窗口不会额外累加。候选优先级用于排序与预算分配，未经过概率校准。

候选的紧图保留待检局部，宽图沿框宽高各向外扩配置比例。复核统一收敛到三个可解析状态。引用编号需要出现在本次提供的卡片列表中，额外编号会记录。默认输出支持旋绕形态的框，并保存证据不足以及其他形态候选的复核。见 [prompts.py](prompts.py)、[candidates.py](candidates.py) 和 [图 3 SVG](figures/flow_candidates.svg)。

## 4. 训练与检验

![人工监督与模型适配](figures/flow_training.png)

训练清单首先按真实事件、日期和原图哈希生成连通分组。每个图像对比样本由查询裁剪、不同组的同型正例、不同组的人工确认反例组成，优先选外观分型接近的反例。图文版用相应正反例的人工描述替换对照图片。损失为 $\mathrm{softplus}((\cos(q,n)-\cos(q,p))/0.10)$。残差投影学习 $\mathrm{normalize}(e+eAB)$，低秩矩阵初始化时残差为零。对比 LoRA 直接对模型最后有效 token 的向量计算同一排序损失。 [Qwen3-VL-Embedding 技术报告](https://arxiv.org/abs/2601.04720)

Instruct 用互补任务训练。完整落入图块的确认框提供坐标，已写的定位短语提供词序列，复核答案提供状态和当前图证据。监督从助手回复开始，图像和用户提示 token 不计入交叉熵。两种 LoRA 均只注入匹配到的语言层，实际目标层会在输出中记录。见 [dataset.py](dataset.py)、[training.py](training.py) 和 [图 4 SVG](figures/flow_training.svg)。 [PEFT 量化适配文档](https://huggingface.co/docs/peft/v0.17.0/developer_guides/quantization)

检查点在一次梯度累积组完成并执行 AdamW 更新后保存。恢复时重放各 epoch 的样本排列，跳过已经消耗的样本，并恢复可训练权重、优化器矩及随机数状态。投影同时保留两个低秩因子供续训，并导出矩阵乘积供推理使用。完整写入临时目录后才发布检查点。见 [checkpoints.py](checkpoints.py)。

候选召回使用去重后 Top-K 与人工框的最佳 IoU。最终评估对完整复核帧做同帧一对一匹配，在 IoU 0.5 上计算 AP 和每帧误报。重合于未决区域且未命中真框的检测计为忽略。检索阶段报告独立三元组的正例是否排在反例之前。见 [evaluation.py](evaluation.py)。

## 5. 重建算法图

```powershell
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py draw-flowcharts
```

生成代码在 [flowcharts.py](flowcharts.py)。每张图保存可编辑文字的 SVG 和 300 DPI PNG。
