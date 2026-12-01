# 双 Qwen 极光涡旋项目代码阅读指南

这份指南对应 `D:\test\test2` 中的服务器部署代码副本，整理日期为 2026 年 11 月 26 日。系统使用 Qwen3-VL-Embedding 做图像与文字检索，使用 Qwen3-VL-Instruct 做分类、定位、短语生成和候选复核，再结合 Grounding DINO 的候选框输出结果。

建议按下表顺序阅读。复制来的原文保留了各自实验阶段的样本数量、示例目录和验证结果。本指南中的当前规模取自这份副本的清单。

| 阅读顺序 | 文件 | 对应问题 |
|---|---|---|
| 1 | [系统与源码总览](D:/test/test2/aurora_qwen/README.md) | 每个模块的职责、命令入口、单张图会产生哪些文件 |
| 2 | [算法与四幅流程图](D:/test/test2/aurora_qwen/ALGORITHMS.md) | 切块、检索、坐标还原、候选复核和训练损失怎样连接 |
| 3 | [知识库说明](D:/test/test2/auroral_knowledge_base/README.md) | 文献卡、图像卡和可见形态证据怎样对应 |
| 4 | [背景知识卡说明](D:/test/test2/auroral_knowledge_base/expansion_context.md) | 宽图、相邻亮弧、成像背景和裁剪边界为什么影响判断 |
| 5 | [扩充知识库说明](D:/test/test2/auroral_knowledge_base/expansion_03/README.md) | 93 张图像卡及 54 张文献卡的来源与角色 |
| 6 | [Qwen 加载与环境说明](D:/test/test2/Qwen_Model_Kit/README.md) | 两种模型的加载封装和原 Windows 便携环境 |
| 7 | [历史工程验证记录](D:/test/test2/aurora_qwen/VERIFICATION.md) | 早期实际试跑、梯度检查和续训检查覆盖了什么 |
| 8 | [最初研究方案](D:/test/test2/auroral_vortex_qwen_grounding_research_plan.md) | 研究目标、基线、消融和论文实验的最初设计 |

算法说明引用的 4 张 PNG 和 4 张 SVG 已放在 [算法图目录](D:/test/test2/aurora_qwen/figures)。PNG 可直接阅读，SVG 保留可编辑的节点文字。

当前推理流程如下。实际函数入口是 [pipeline.py](D:/test/test2/aurora_qwen/pipeline.py) 中的 `run_image`。

```mermaid
flowchart TD
    A["待检测整图"] --> B["按配置生成多尺度窗口"]
    B --> C["Embedding 编码窗口及周边视图"]
    K["训练日期范围内的图像卡和文献卡"] --> D["按角色检索参考知识"]
    C --> D
    B --> E["Instruct 读取窗口、整图上下文和参考"]
    D --> E
    E --> F["直接预测局部框与英文定位短语"]
    F --> G["Grounding DINO 根据短语提出候选框"]
    B --> G
    F --> H["还原原图坐标、合并候选并排序"]
    G --> H
    H --> I["候选紧裁剪和宽裁剪"]
    I --> J["Embedding 再检索参考"]
    K --> J
    I --> L["Instruct 复核形态、证据和引用"]
    J --> L
    L --> M["支持涡旋、其他形态或证据不足"]
    M --> N["保存最终框、叠加图及全过程记录"]
```

当前评测脚本启用 `geometry_only_tiles=True`，窗口预算按几何规则选择。Embedding 仍参与两轮知识检索。具体启用的窗口、检索角色和候选预算可以在 [当前配置](D:/test/test2/aurora_qwen/runs/grouped_validation_10x4_01/data/config.toml) 和逐图的 `00_manifest.json` 中核对。

| 源码 | 建议重点查看 |
|---|---|
| [run.py](D:/test/test2/aurora_qwen/run.py) 与 [命令分派](D:/test/test2/aurora_qwen/__main__.py) | 命令行参数怎样传到训练或推理函数 |
| [config.py](D:/test/test2/aurora_qwen/config.py) | 配置路径怎样相对 TOML 文件解析 |
| [geometry.py](D:/test/test2/aurora_qwen/geometry.py) | 窗口坐标、扩边、Qwen 的 0–1000 坐标怎样换回原图 |
| [knowledge.py](D:/test/test2/aurora_qwen/knowledge.py) | 知识卡角色、向量索引、训练日期白名单和同帧同日过滤 |
| [adapters.py](D:/test/test2/aurora_qwen/adapters.py) | 三种模型的调用、参考图顺序、编码与驻留模型复用 |
| [qwen_core.py](D:/test/test2/Qwen_Model_Kit/examples/qwen_core.py) | Qwen 底模、量化和 BF16 的实际加载方式 |
| [prompts.py](D:/test/test2/aurora_qwen/prompts.py) | 分类、定位、紧宽图复核、三图证据解释的提示和输出校验 |
| [candidates.py](D:/test/test2/aurora_qwen/candidates.py) | DINO 候选去重、两分支候选合并和排序 |
| [dataset.py](D:/test/test2/aurora_qwen/dataset.py) | 通用标注、分组、对比记录和 SFT 记录的生成逻辑 |
| [training.py](D:/test/test2/aurora_qwen/training.py) | 对比损失、回复 token 掩蔽、LoRA 注入、成批训练与累积 |
| [checkpoints.py](D:/test/test2/aurora_qwen/checkpoints.py) | 权重、优化器、随机状态和样本位置的保存与恢复 |
| [evaluation.py](D:/test/test2/aurora_qwen/evaluation.py) | 检索成对排序和完整复核帧的定位评估 |
| [整轮训练调度](D:/test/test2/aurora_qwen/cache/run_grouped_10x4.sh) | Embedding 选择、Instruct 分段训练、验证和最终测试 |
| [逐图推理审计](D:/test/test2/aurora_qwen/cache/remote_train_audit.py) | 图像清单怎样变成逐图产物、结果表和 HTML |
| [检查点评分](D:/test/test2/aurora_qwen/cache/validate_grouped_checkpoint.py) | 全开发集分类、定位面板、比较表和最佳轮次 |

当前数据统计见 [data_policy.json](D:/test/test2/aurora_qwen/runs/grouped_validation_10x4_01/data/data_policy.json)。`0` 表示非涡旋，`1` 表示涡旋。分组使用拍摄日期代理事件，训练、开发验证及独立测试之间隔离日期和原图哈希。

| 用途 | 规模 | 对应清单 |
|---|---|---|
| Instruct 训练 | 3,287 张图，4,510 条记录 | [train_instruct.jsonl](D:/test/test2/aurora_qwen/runs/grouped_validation_10x4_01/data/train_instruct.jsonl) |
| 开发验证 | 658 张图，291 张非涡旋、367 张涡旋 | [val_manifest.jsonl](D:/test/test2/aurora_qwen/runs/grouped_validation_10x4_01/data/val_manifest.jsonl) |
| 日期隔离测试 | 110 张图，46 张非涡旋、64 张涡旋 | [test_manifest.jsonl](D:/test/test2/aurora_qwen/runs/grouped_validation_10x4_01/data/test_manifest.jsonl) |
| 原 val 全量推理 | 1,095 张图，包含上述 110 张测试图 | [original_val_manifest.jsonl](D:/test/test2/aurora_qwen/runs/grouped_validation_10x4_01/data/original_val_manifest.jsonl) |
| Embedding 训练 | 54 条，图搜图和图搜文各 27 条，9 张查询图 | [train_embedding.jsonl](D:/test/test2/aurora_qwen/runs/grouped_validation_10x4_01/data/train_embedding.jsonl) |
| Embedding 验证 | 16 条，两种检索各 8 条，4 张查询图、3 个日期 | [val_embedding.jsonl](D:/test/test2/aurora_qwen/runs/grouped_validation_10x4_01/data/val_embedding.jsonl) |
| 定位诊断面板 | 4 张带复核正框的图及 32 张非涡旋图 | [localization_val.jsonl](D:/test/test2/aurora_qwen/runs/grouped_validation_10x4_01/data/localization_val.jsonl) |

Instruct 的记录分为 3,287 条分类、239 条候选复核、80 条定位和 904 条三图证据解释。同一张图可以贡献多条记录。Embedding 每条对比记录含一个查询、一个正例和一个反例，图文记录用文字作为对照项。

为隔离测试日期，原 train 中同属这些日期的 435 张图也被留出。因此当前训练图和开发验证图合计 3,945 张。原 val 全量图中仍有 819 张与当前训练图共享拍摄时间戳，日期隔离的 110 张测试成绩需单独查看。日期代理的独立性也需要观测日志进一步核实。

训练日期筛选后有 71 张图像卡进入当前参考库。文献原文件共含 54 张卡，`read_cards` 只加载 `scope=single_frame` 的文字卡。图像卡再经过角色资格和日期过滤。检查实际提示内容时，应查看每张图的检索记录与模型输入。

Embedding 的损失是

$$
L=\mathrm{softplus}\left(\frac{\cos(q,n)-\cos(q,p)}{0.10}\right).
$$

训练损失下降表示训练查询的正例和反例逐渐分开。当前检索验证报告成对排序准确率与平均分差。完整知识库上的 Top-K 命中率仍需额外的检索相关性标注。

Instruct 用回复部分的交叉熵训练。用户提示、图片 token 和补齐位置被掩蔽，成批损失按记录等权平均。`12×4` 对应单次 12 条、累计 4 次、每次权重更新最多 48 条。代码内部 `--grad-accum` 接收每次更新的总记录数，因此传值为 `48`。每轮最后不足 48 条的记录仍参与训练。4,510 条记录对应每轮 94 次更新，100 轮计划为 9,400 步。

调度脚本文件名沿用 `run_grouped_10x4.sh`，通过环境变量 `INSTRUCT_MICRO_BATCH=12` 选择当前批大小，通过 `FIXED_EMBEDDING_EPOCH=10` 选择检索权重。Instruct 每段续训保留模型、优化器与随机状态，阶段目标轮次依次为 1、5、10、20，之后每 10 轮直到 100。第一段日志的 `step=1/94` 表示第一段的上限为 94 步。续训预算在后续阶段递增。

开发验证使用 658 张图的分类 F1 选择 Instruct 检查点，平衡准确率用于同分比较。36 张定位面板报告候选召回、最终框召回和非涡旋出框数量。4 张定位正例的覆盖较少，定位结果用于观察具体问题。调度脚本完成模型选择后才对原 val 全量推理，再汇总 110 张日期隔离测试图。

训练目录名沿用 `grouped_validation_10x4_01`。采用 `12×4` 时，模型输出进入 `instruct_12x4`，验证进入 `validation_12x4`，日志仍写在该训练目录下的 `instruct.log`、`validation.log`、`test.log` 和 `stages.log`。

本代码副本包含最新上传的 RTX 5060 Ti 精度修复。当前 `config.toml` 使用 BF16 Embedding 和 NF4 量化、BF16 计算的 Instruct；原 RTX 4060 Ti 配置保存在同目录的 `config_original_4060ti.toml`。新机上的这次 BF16 修复尚未完成训练验证，复制操作已核对源码一致性及 Python、TOML 语法。

运行依赖训练原图、知识卡裁剪、模型权重、LoRA 检查点及 Python 环境。这些二进制资源需要单独准备。相对路径的解析方式见 `config.py`，原目录布局与权重记录见 `base_weights.sha256`。旧服务器最近一轮的检查点当前未在本地找到。
