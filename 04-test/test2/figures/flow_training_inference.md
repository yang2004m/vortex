# 训练目的、损失函数与完整推理流程

图 1 按 2026 年 11 月 26 日的部署代码副本绘制。两条训练线分别标明输入监督、学习目的、前向计算、实际损失、反向传播、更新参数和验证指标，然后连接到完整的逐图推理过程。

![完整训练与推理流程](D:/test/test2/figures/flow_training_inference.png)

[可编辑 SVG](D:/test/test2/figures/flow_training_inference.svg) 与 [绘图源码](D:/test/test2/figures/draw_training_inference.py) 已配套保存。PNG 分辨率为 7200×12000，导出精度为 300 DPI。橙色节点给出损失公式，橙色回路表示更新 LoRA 后继续处理下一批。

阅读时先看上方数据分组，再看左右两条训练线，最后沿下方的箭头阅读逐图推理。Embedding 和 Instruct 各自训练语言层 LoRA。前者产生检索向量，后者产生定位框、定位短语和复核回答。Grounding DINO 使用固定的预训练权重接收形态短语。

Embedding 的训练目的，是让正确案例和相关解释相对于易混反例排得更靠前。查询图、正例和反例经过编码与归一化后，得到向量 q、p、n。图搜图的 p、n 来自裁剪图，图搜文的 p、n 来自对应文字。

$$
s_+=\cos(q,p),\qquad s_-=\cos(q,n)
$$

$$
L_E=\frac{1}{B_E}\sum_{i=1}^{B_E}
\log\left(1+\exp\left(\frac{s_{-,i}-s_{+,i}}{0.10}\right)\right)
$$

代码中的 `_contrastive` 使用 `softplus` 计算这项平滑排序损失。正例相对反例的分差越大，损失越小。AdamW 更新语言层 q/k/v/o 及 up/down/gate 投影中的 LoRA 参数，每次累计 8 条记录。底模和视觉参数保持冻结。

Instruct 的训练目的由四类目标回复共同表达。各条记录在实际批次中等权平均，因此清单数量也会影响任务在训练中出现的频率。

| 任务 | 记录数 | 清单占比 | 训练希望模型输出什么 |
|---|---:|---:|---|
| 整图分类 | 3,287 | 72.88% | `vortex` 布尔值，表示是否可见局部回卷 |
| 定位 | 80 | 1.77% | 归一化框坐标，以及记录中已有的英文形态短语 |
| 候选复核 | 239 | 5.30% | 支持涡旋、其他形态或证据不足，并解释图像证据 |
| 证据解释 | 904 | 20.04% | 用整图、紧图和宽图核实候选描述，并给出证据 |

这些目标回复都转成 token。给定输入图像与提示 `x_i`，使用正确回复序列监督后续 token 的条件概率。令 `T_i` 为第 i 条记录中有效的助手回复位置。

$$
L_i=-\frac{1}{|T_i|}
\sum_{t\in T_i}\log p_\theta(y_{i,t}\mid x_i,y_{i,<t}),
\qquad
L_I=\frac{1}{B}\sum_{i=1}^{B}L_i
$$

四类任务共用助手回复交叉熵。图片、用户提示及 padding 位置被掩蔽。框坐标也通过目标回复 token 接受监督。正确目标 token 的条件概率提高时，对应交叉熵下降。实际实现见 `_sft_example`、`_assistant_suffix_loss` 和 `_instruct_batch_loss`。

Instruct 的 AdamW 只更新语言层 q/k/v/o 投影中的 LoRA 参数。每次前向并行 12 条记录，累计 4 次后更新权重。各个微批损失按实际记录数占本次更新记录数的比例加权，最后不足 48 条的尾批仍参与更新。

| 位置 | 实际记录或比较的量 | 用途 |
|---|---|---|
| `embedding.log` 的 `loss` | 本次权重更新所用记录的平均 L_E | 观察训练查询的正反例分离 |
| `instruct.log` 的 `loss` | 本次权重更新所用记录的平均 L_I | 观察混合任务目标回复的拟合 |
| Embedding 留出验证 | 成对排序准确率、平均余弦分差 | 检查未参与训练的查询能否排对 |
| Instruct 开发验证 | 分类 F1、平衡准确率、定位诊断指标 | 比较检查点并选择模型 |

日志中的 loss 对应被打印的那次优化步。四类 Instruct 任务的单独损失曲线目前需要额外的逐任务日志，现有混合 loss 由当次实际任务组合共同决定。定位召回和误报由输出框计算，开发集 F1 由生成的分类答案计算。

训练原图为 3,287 张，开发验证为 658 张，日期隔离测试为 110 张。测试图来自原 val，原 val 的 1,095 张图仍会全量推理。Embedding 的 54 条训练记录和 16 条验证记录分别包含图搜图、图搜文两类任务。检索验证使用 4 张留出查询图。

当前采用 Embedding 第 10 轮的权重和 Instruct 的 12×4 批配置。Instruct 每次权重更新最多使用 48 条记录，每轮保留尾批并完成 94 次更新。100 轮对应计划 9,400 步。调度脚本在预设阶段做验证，使用 658 张图的分类 F1 选择检查点，定位面板另报告框的召回和非涡旋出框数量。

开发验证中的定位面板会走图中下半部分的检索、定位与复核流程，整图分类支路提供分类评分。日期隔离测试用于模型选择完成后的汇总。图中两条绿色权重连线表示加载已选模型，各模型在推理阶段复用相同权重。

每张图的过程文件可以从 00 输入清单一直回查到 05 最终结果。候选的紧图、宽图、检索参考、模型原始回答和引用保留在中间目录。

本图描述当前代码的流程和训练计划。新机 BF16 修复版本尚未完成训练验证，图中的 100 轮计划与测试报告节点对应预定步骤。定位验证只含 4 张带复核正框的图，拍摄日期用作事件分组代理。

主要依据为 [数据清单](D:/test/test2/code1/aurora_qwen/runs/grouped_validation_10x4_01/data/data_policy.json)、[训练实现](D:/test/test2/code1/aurora_qwen/training.py)、[推理实现](D:/test/test2/code1/aurora_qwen/pipeline.py) 和 [训练调度脚本](D:/test/test2/code1/aurora_qwen/cache/run_grouped_10x4.sh)。

安装有 Matplotlib 和 Microsoft YaHei 字体的 Python 环境可重画本图。

```powershell
python -B D:/test/test2/figures/draw_training_inference.py --project D:/test/test2/code1 --out D:/test/test2/figures
```
