# 五视图文字检索与动态定位

该目录实现[新版推理架构](../figures/新版完整推理架构_五视图检索与动态定位.png)。旧五轮实验是先导基线，两种数据划分与同一时刻过滤沿用其清单。当前云端目录为 `/hy-tmp/aurora_runtime/five-view-text-prompt-mb8-20261130`。

## 实验步骤

1. **图文映射。** 每组从底模适配 Qwen Embedding，使用训练分区的图搜图和图搜文三元组，Qwen 使用原生 BF16。
2. **五视图检索。** 五个视图逐一编码。整图和局部窗查询对应尺度的训练参考文字库，排除同一观测时刻的全部参考。正负参考各300字以内。去重后至多保留两个正例、两个形似反例，提示中只标注参考来自输入的哪个视图。
3. **整图多任务训练。** 以旧实验本组第 5 轮 Instruct LoRA 初始化。Instruct 读取原图、参考文字与固定任务指令，重新训练独立二分类头，同时适配文本生成。二分类用人工帧标签，英文定位文本根据人工框的形态分型生成模板，缺少分型时使用固定短语。模板是本轮的弱文本监督。
4. **动态定位及对照。** 复用旧实验本组第 5 轮 DINO 检查点。固定短语和动态短语使用同一 DINO、五视图、分类分数与门控阈值。提示为空、截断或违反格式时回退固定短语。验证阈值按动态组选择，负帧误出框预算为 5%。报告最终出框、候选最高框命中、提示回退次数和共同测试结果。
5. **单图推理。** 同一套检查点可对新图返回检索参考、帧标签、分类分数、定位提示和最终零或一框。阴性会提前退出，离线对照则为全部评估帧生成两类提示下的候选，便于诊断。

两种数据划分各累计训练 5 轮。Embedding 每次前向 8 个三元组，Instruct 每次前向 8 张整图，每次更新的有效 batch 都是 8。Instruct 在同批对齐长短不同的提示和回复，分别计算逐帧分类与逐回复文本损失，再按帧平均。DINO 保持本组基线权重，固定提示和动态提示使用同一定位器。

初始任务误设为 1 轮。第 2–5 轮从已经训练的权重和优化器状态恢复，学习率沿用第 1 轮结束时的 5e-6。每轮做验证推理，第 5 轮再次执行测试。首次任务已在第 1 轮评估测试集，这些结果留作阶段记录。

## 等待与运行

基线五轮实验已完成。当前新版两组在第 1 轮结束后由 `continue_to_epoch5.sh` 接续到第 5 轮。续训任务先核验两组第 1 轮的权重和推理结果。

```bash
cd /hy-tmp/aurora_runtime/five-view-text-prompt-mb8-20261130
tail -f formal.log
# 第 2–5 轮改看 continuation.log。
```

每组每轮分别保存 `epoch-XX/retrieval/`、Embedding 与 Instruct 检查点和 `epoch-XX/inference/`。推理目录包括动态和固定两组逐帧 JSONL 及 `metrics.json`。

## 第 6 轮补充实验

`run_epoch6.sh` 在两组第 5 轮评估完成后，从第 5 轮检查点继承权重和优化器状态，各续跑一轮。第 6 轮使用原验证清单，按同一阈值选择规则评估，并保留第 5 轮作为原定测试终点。进度见服务器上的 `epoch6.log`。两组完成后，`epoch05-06-validation.json` 汇总固定与动态提示的 IoU@0.40、IoU@0.50、IoU@0.75、阳性平均 IoU 和负帧误出框数。

## 使用正式检查点运行单图

```bash
cd /hy-tmp/aurora_runtime/five-view-text-prompt-mb8-20261130
export PYTHONPATH="$PWD/code"
group=within_capture_s42
baseline=/hy-tmp/aurora_runtime/five-view-joint-e5-bf16-20261130/formal
/hy-tmp/aurora_runtime/.venv/bin/python -m aurora_qwen.text_prompt_experiment predict \
  /path/to/image.png "formal/$group/epoch-01" "$baseline/$group/epoch-05/train-dino" one-frame.json
```

图像文件名包含原拍摄键时，按该键排除同源参考。文件名未包含拍摄键且该观测曾进入图库时，可以用 `--capture N20031219G033143` 指定实际拍摄键。
