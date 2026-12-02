# 2026-12-02 极光涡旋定位实验日志

日期使用北京时间。当天从 DINO 提示词和候选质量出发，比较了图像级门控、候选框复核，以及从预训练底模重新训练的 Qwen 框级复核。主方案用固定英文提示词在五个视图中生成 DINO 首选框，再由 Qwen 看整图和扩边候选，决定保留一框或输出空结果。

[从底模重训结果](results/b-fresh-lora/fresh_lora_summary.json) · [LoRA 与难负样本加权消融](results/b-factorial-ablation/factorial_summary.json) · [漏检复核](results/fresh-b-rejected-audit/复核结论.md) · [运行日志](logs/) · [实验代码](code/)

## 数据与指标

- 按观测日期隔离。可用整图为训练 3,965 张、验证 768 张、测试 741 张。测试集有 348 张涡旋图和 393 张非涡旋图。各切分日期不重叠，已核对相同图像字节未跨切分重复。
- 五视图由整图和四个重叠象限组成，候选统一映射到原图坐标。Top-5 诊断在原图坐标下按 IoU 0.65 去重。
- 真框命中以全部涡旋图为分母。系统须实际出框，且该框与某个人工真框的 IoU 达到门槛。非涡旋误出框以全部非涡旋图为分母。
- 1%、3%、5% 是验证集校准预算。表中真框命中默认使用 IoU ≥ 0.50。测试日期已经用于多轮开发诊断。用测试标签计算同误报数曲线、用真框挑选提示词等结果只用于诊断。

## 实验记录

- [固定提示词＋Qwen 逐图形态线索](grounded-prompt-complement/README.md) 使用独立整图分类头与区域形态线索头。逐图组命中 191/348，非涡旋误出框 24/393。页面包括统一与打乱提示对照、服务器运行日志及复现入口。

| 实验 | 对照与主要结果 |
|---|---|
| [逐图提示、打乱提示和自身中文描述](results/prompt-controls/comparison.json) | 同一套 DINO 和五视图。原固定词命中 312/348，逐图选词 306/348，打乱后 303/348。直接输入自身中文描述为 298/348，加英文定位指令为 308/348。逐图选词相对打乱的日期配对区间跨过零。 |
| [完整英文译文](results/prompt-translation/translation_comparison.json) | 将 348 条标注说明完整翻译，再比较有无英文定位指令。只给译文命中 259/348，加指令为 286/348，原固定词为 312/348。英文文本无未知 token，未超出长度限制。347 条由模型翻译，1 条在重试失败后补译。 |
| [四类短形态线索](results/train-cue-screen/cue_screen.json) | 仅用训练日期，237 张选择规则，另用 44 个训练日期的 127 张图检查。原固定词命中 115/127；筛选出的固定词为 114/127；按标注逐图选择为 110/127；看过真框后为每张挑词的诊断上限为 116/127。 |
| [门控和 Top-5 诊断](results/gate-topk/gate_topk_summary.json) | 正样本的 Top-1/3/5 覆盖为 312/337/345。原硬门控保留 73 个真框，拒绝 239 个正确 Top-1。按验证集 1% 预算校准的级联在测试上命中 105 张、误出框 18 张，DINO 调用 421/741 次。 |
| [DINO 先检与 Qwen 临界复核](results/dino-first/gate_design.json) | 用不同的 16 个验证日期拟合与校准，限制 Qwen 的分数修正幅度。验证集 1% 预算下，测试命中 134/348，误出框 22/393，调用 Qwen 202/741 次。同预算的 DINO 单独判断为 103/348 和 17/393。 |
| [候选框 A/B/C/D](results/qwen-review/review_summary.json) | A 为 DINO 单独出框，B 为 Qwen 复核首选框，C 为 Qwen 重排 Top-5，D 为 C 加 Embedding 检索。冻结主干，使用 2,048 个训练候选拟合线性头。验证集 5% 预算下，A/B/C/D 命中 179/145/118/116 张，误出框 32/9/15/17 张。预热串行单图平均约 161/293/400/782 毫秒。另有[同误报数诊断](results/qwen-review/matched_test_false_boxes.json)。 |
| [B 组 Top-1 专项头](results/qwen-top1/top1_review_summary.json) | 比较旧头、2,048 条等量 Top-1 和 3,875 条全量 Top-1。验证集 5% 预算下，命中 145/136/140 张，误出框 9/9/10 张。全量 Top-1 在 3% 预算下比旧头多命中 26 张，多误出框 1 张。 |
| [从预训练底模重训 B 组](results/b-fresh-lora/fresh_lora_summary.json) | 重新建立 Qwen LoRA 和线性头，固定 DINO，使用 3,875 条监督。BF16、LoRA rank 8、micro-batch 8、梯度累积 2，错框加权 4 倍。五轮验证命中为 158、153、162、163、154，各误出框 21/429。验证选出的第 4 轮测试命中 182/348，误出框 13/393。旧 B 为 145/348 和 9/393，DINO 单独出框为 179/348 和 32/393。 |
| [LoRA × 错框加权消融](results/b-factorial-ablation/factorial_summary.json) | 共用 3,875 条监督、底模、候选和五轮预算，比较错框权重 1 或 4。冻结主干两组命中 162/159，误出框 36/35。LoRA 两组命中 185/182，误出框均为 13。日期配对后，误出框下降的证据比命中率增加更明确，额外加权未见稳定收益。 |
| [Event 推理](results/Event-B-review/summary.json) | 锁定加权第 4 轮与原验证阈值，运行 433 张、7 个新观测日期。4 张出框，429 张无框。日期和字节哈希无重叠。缺少可用真值，且随后确认 Event 本身有问题，故排除在正式复验之外。 |
| [被拒正确框复核](results/fresh-b-rejected-audit/复核结论.md) | 核对 312 个正确 DINO Top-1 中被新 B 拒绝的 130 个。73 个拒绝框 IoU ≥ 0.75，只有 1 个的真框被获胜视图截断，30 个观测时刻的不同处理版本出现不同决策。测试反事实下调阈值 0.10 可救回 14 个正确框，同时多出 1 个非涡旋误框。 |

## 运行入口

项目运行库沿用[五视图文字检索与动态定位代码](../../04-test/test3/五视图文字检索动态定位/code/)。本次用到的核心模块和该目录中的版本已逐文件核对。复现需要提供原日期隔离清单、底模及 DINO 检查点、服务器运行配置、验证和测试的 Top-5 候选，以及上一轮训练日期的 Top-1 候选与旧头对照。加权主实验保留[当时运行的代码快照](code/snapshots/qwen_b_fresh_lora_weighted.py)，可结合[参数与输入哈希](results/b-fresh-lora/run-setup.json)核对。

在仓库根目录运行。MANIFEST、PREVIOUS_TOP1、TOPK、MODEL_CONFIG 和 RUN_DIR 分别指向日期清单、上轮 Top-1 实验结果、验证和测试候选目录、运行配置及新输出目录。

~~~bash
repo="$(pwd)"
experiment="$repo/experiments/2026-12-02"
export PYTHONPATH="$experiment/code:$repo/04-test/test3/五视图文字检索动态定位/code"

python -u "$experiment/code/qwen_b_fresh_lora.py" \
  "$MANIFEST" "$PREVIOUS_TOP1" "$TOPK" "$MODEL_CONFIG" "$RUN_DIR/lora-weight-4" \
  --epochs 5 --batch 8 --accumulation 2 --wrong-box-weight 4

python -u "$experiment/code/qwen_b_fresh_lora.py" \
  "$MANIFEST" "$PREVIOUS_TOP1" "$TOPK" "$MODEL_CONFIG" "$RUN_DIR/lora-weight-1" \
  --epochs 5 --batch 8 --accumulation 2 --wrong-box-weight 1

python -u "$experiment/code/qwen_b_head_only_ablation.py" \
  "$MANIFEST" "$PREVIOUS_TOP1" "$TOPK" "$MODEL_CONFIG" "$RUN_DIR/head-controls"
~~~

## 本地运行记录

[B 组训练日志](logs/b-fresh-lora/run.txt) · [逐步训练损失](logs/b-fresh-lora/training-loss.jsonl) · [不加权 LoRA 日志](logs/b-factorial-ablation/lora-unweighted.txt) · [冻结主干对照日志](logs/b-factorial-ablation/head-only.txt) · [Event 推理日志](logs/Event-B-review/run.txt)

两组冻结主干对照的逐优化步损失原文件没有包含在本地归档里。服务器拒绝连接后未能补录。这两组的终端日志、每轮验证指标、测试汇总均已留存。训练数据、逐图预测、人工标注、观测图和权重按项目既有方式单独管理。
