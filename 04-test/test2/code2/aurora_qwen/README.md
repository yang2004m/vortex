# 双 Qwen 极光涡旋定位系统

本项目接入工作区已有的极光图像、参考卡和模型权重。默认执行图搜图、图搜文字、双分支定位和候选复核。源码顶部标有模块职责与数据流，公式、训练目标和四幅算法图见 [算法说明](ALGORITHMS.md)。

默认推理配置接入了 [扩充知识库](../auroral_knowledge_base/expansion_03/README.md)。与历史轻量试验对照时可用原 `smoke_local.toml`，同预算的新库配置为 `expanded_kb_local.toml`。

## 日常运行

在 `code2` 里修改 [项目配置.toml](../项目配置.toml)，填写本次的步骤、输入路径、输出目录和超参数。

```powershell
.\run_project.bat --check
.\run_project.bat
```

配置文件带有各任务的默认值。从原始人工标注开始时，可按 [从原始数据开始](../../从原始数据开始.md) 执行。下面的独立命令用于复跑已有实验或调试某个模块。

## 独立命令

在工作区根目录启动 PowerShell。本机便携 Python 的导入路径是隔离的，因此命令通过 `run.py` 进入项目。

```powershell
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py --help
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py self-test --lora-interface
```

单张图示例使用开发样本 111，已从原始文件名核对观测日期。输出目录需选一个新名字。换自己的图时使用其路径，程序优先从文件名读取日期。

```powershell
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py --config .\aurora_qwen\smoke_local.toml detect .\aurora_pilot\runs\pilot_01\00_inputs\cases\111\original.jpg --date 20081221 --out .\aurora_qwen\runs\first_try
```

省略 `--config` 会使用 [config.toml](config.toml)，默认三个尺度、六个定位窗口、最多八个候选进入复核，并给宽视场背景卡分配独立配额。轻量配置 [smoke_local.toml](smoke_local.toml) 使用两个窗口及两个复核名额，并把背景文献和形态文献放在同一文字池。它适合验证本机链路和复跑已有记录。模型逐阶段加载，时间和显存会随图块数、参考图数及像素预算变化。

## 单图产物

| 路径 | 可以检查什么 |
|---|---|
| `00_manifest.json`、`input.png` | 原图哈希、日期和事件、配置、模型身份、索引路径及图片快照 |
| `01_windows.json`、`tiles/` | 全部窗口的原图坐标、所选窗口、逐角色排名和被排除的卡 |
| `02_localization/*_qwen.json` | 提示、图像顺序、原始回答、解析后的原图框与定位短语 |
| `02_localization/*_dino.json` 和 `*_dino_raw.npz` | 实际输入短语、回退记录、原始 logits、坐标和分支候选 |
| `03_candidates.json` | 全部分支框、合并候选、来源和排序优先级 |
| `04_review/C*/` | 候选紧图、宽图、二次检索、提示、回答、引用与判定 |
| `05_result.json`、`overlay.png` | 最终框及候选复核汇总，以及框在原图上的叠加图 |

实跑索引与诊断见 [验证记录](VERIFICATION.md)。

## 人工复核和数据分组

已导出 [113 条待复核记录](data/reviews_pending.jsonl)。每条记录保留原人工框，已有描述进入 `pre_review_hint`。复核后可在副本填写以下字段。

| 字段 | 填写方式 |
|---|---|
| `event_id` | 按观测日志填写真实事件编号，可通过 `--event-map` 提供日期到事件的 JSON 对象 |
| `complete` | 整帧已核对且相关区域都已标记时填写 `true`。经过完整复核的无目标整帧可使用空 `regions` |
| `regions[].status` | `supports_vortex`、`other_shape`、`insufficient` 或 `pending` |
| `regions[].box` | 原图半开像素坐标 `[x0,y0,x1,y1]` |
| `evidence` | 当前图的可追踪亮弧、连通关系、背景干扰或证据缺失位置 |
| `phrase` | 可选。人工确认的英文定位短语，如 `curling auroral arc` |
| `morphology` | 用稳定名称标注外观。同型跨事件正例进入匹配对，外观相近的折返优先当困难负例 |
| `reference_ids` 和 `card_ids` | 可选。前者为提供给 SFT 的参考卡，后者为人工解释实际使用的卡 |
| `candidate_reviews` | 实际候选框的判定和证据。可用 `queue-candidates` 从批量运行导入待审项 |

程序按事件、文件名日期、原图 SHA-256 的连通组划分。已有的 [开发划分](data/development_split.jsonl) 用日期作为代理分组。正式盲测要根据观测日志核实分组，并隔离之前参与过建库、试跑和调参的夜晚。改变样本标签时保留已锁定的正式划分。

```powershell
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py split-data .\aurora_qwen\data\reviews_verified.jsonl --event-map .\aurora_qwen\data\events.json --out .\aurora_qwen\data\split_v1.jsonl
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py prepare-training .\aurora_qwen\data\split_v1.jsonl --out .\aurora_qwen\data\training_v1
```

要从已有标注重新导出复核清单，可以使用下列命令。导出新文件保留历史结果。

```powershell
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py bootstrap-review --annotations .\vortex_samples --hints .\auroral_knowledge_base\image_evidence.jsonl --out .\aurora_qwen\data\reviews_v2.jsonl
```

## 三条适配路线

| 命令 | 优化对象 | 可加载的产物 |
|---|---|---|
| `train-projection` | 冻结 Embedding，CPU 优化低秩残差投影。一次编码后复用向量 | `projection.npz`，用 `--projection` |
| `train-embedding` | Embedding 语言侧 LoRA，跨事件图像及图文三元组对比损失 | `adapter/`，用 `--embedding-adapter` |
| `train-instruct` | Instruct 语言侧 LoRA，监督定位以及紧、宽图复核。视觉编码器与连接层冻结 | `adapter/`，用 `--instruct-adapter` |

现有便携环境的 PEFT 已安装到项目缓存目录。迁移到其他机器时，通过同一 Python 装入 [训练依赖](requirements-train.txt)。如系统临时目录不可写，将 pip 临时目录定向到工作区。

```powershell
& .\Qwen_Model_Kit\python.bat -m pip install --no-deps -r .\aurora_qwen\requirements-train.txt --target .\aurora_qwen\cache\python-deps
```

有人工确认的训练清单后，先用 `--max-steps 1 --grad-accum 1` 验证真实权重下的显存和梯度。

```powershell
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py train-projection .\aurora_qwen\data\training_v1\train_embedding.jsonl --out .\aurora_qwen\runs\projection_v1
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py train-embedding .\aurora_qwen\data\training_v1\train_embedding.jsonl --out .\aurora_qwen\runs\embedding_step1 --max-steps 1 --grad-accum 1
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py train-instruct .\aurora_qwen\data\training_v1\train_instruct.jsonl --out .\aurora_qwen\runs\instruct_step1 --max-steps 1 --grad-accum 1
```

三个命令会保存数据哈希、优化步与损失。LoRA 命令还会记录实际注入的层和参数数。投影保存期望的基础 Embedding 版本，加载时自动核对。分别训练的 Embedding LoRA 和基础投影用于独立对照。需要叠加时，可以先加载 Embedding LoRA 重新训练投影。

### 保存检查点和继续训练

三条训练路线都支持 `--resume-from`。它接受一段训练的输出目录，也可以直接指定其中某个 `checkpoints/step-000000NN` 目录。传入训练目录时会选最近一次完整保存的检查点。

```powershell
# 先训练到第 8 轮，保存每 2 轮的权重，长轮次内额外每 20 步保存。
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py --config .\aurora_qwen\smoke_local.toml train-instruct .\aurora_qwen\data\training_v1\train_instruct.jsonl --out .\aurora_qwen\runs\instruct_8e --epochs 8 --rank 4 --grad-accum 4 --save-every-epochs 2 --save-every-steps 20
# 沿用同一数据和配置，从最近保存的位置接着训练到累计第 12 轮。
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py --config .\aurora_qwen\smoke_local.toml train-instruct .\aurora_qwen\data\training_v1\train_instruct.jsonl --resume-from .\aurora_qwen\runs\instruct_8e --out .\aurora_qwen\runs\instruct_12e --epochs 12
```

- `--epochs` 和 `--max-steps` 都表示累计预算。从第 8 轮完成的权重续到 `--epochs 12`，会再训练 4 轮。恢复时省略两者则沿用上段预算。显式设置 `--epochs` 时，旧的步数上限清除，新的步数上限可用 `--max-steps` 指定。
- `--save-every-epochs` 默认每 2 轮保存。投影实验可用 `--save-every-epochs 3`。每步保存独立配置，两个频率都设为 0 时仍保存最后一个检查点。中断后从最近完成保存的优化步恢复。
- 检查点的 `training_state.pt` 保存可训练权重、AdamW 状态、损失历史与 CPU/CUDA 随机数状态，`progress.json` 记录优化步和下一批样本位置。程序核对数据、底模、配置和学习率等设置，沿用未重新传入的训练超参数。每段续训使用新输出目录，原有权重和评估结果可继续查阅。
- 各检查点自带 `adapter/` 或 `projection.npz`，可直接用于逐轮验证。先前只导出适配器或投影文件的试跑缺少优化器和样本位置，完整断点续训从带 `training_state.pt` 的版本开始。

## 批量推理与消融

```powershell
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py detect-batch .\aurora_qwen\data\split_v1.jsonl --split test --out .\aurora_qwen\runs\test_dynamic
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py evaluate .\aurora_qwen\data\split_v1.jsonl .\aurora_qwen\runs\test_dynamic --split test --top-k 8 --out .\aurora_qwen\runs\test_dynamic\metrics.json
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py evaluate-retrieval .\aurora_qwen\data\training_v1\val_embedding.jsonl --projection .\aurora_qwen\runs\projection_v1\projection.npz --out .\aurora_qwen\runs\projection_v1\retrieval_metrics.json
```

定位消融用 `--branches qwen|dino|both`，知识消融用 `--knowledge none|fixed|dynamic`，复核消融加 `--no-verify`。DINO 固定短语对照加 `--static-phrase`。若只比较知识内容的作用，各组都加 `--geometry-only-tiles` 在相同窗口上运行。用相同输入清单和 Top-K 比较候选召回，另记录各组模型路径、切块预算及耗时。测试目录默认按训练日期限制图像参考。`evaluate` 计算完整复核帧的候选召回、AP50、每帧误报、过大首框数和正向分组命中。检索评估分别返回图搜图和图搜文字的正反例成对排序准确率。

已完成的训练划分可用于回收候选并保留分组字段。

```powershell
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py detect-batch .\aurora_qwen\data\split_v1.jsonl --split train --out .\aurora_qwen\runs\train_candidates
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py queue-candidates .\aurora_qwen\data\split_v1.jsonl .\aurora_qwen\runs\train_candidates --out .\aurora_qwen\data\split_candidate_review.jsonl
```

## 源码索引

| 文件 | 输入 → 输出 |
|---|---|
| [run.py](run.py)、[\_\_main\_\_.py](__main__.py) | 启动便携 Python、解析命令行 |
| [config.py](config.py)、[项目配置.toml](../项目配置.toml) | 读取并解析运行配置和本地路径 |
| [workflow.py](workflow.py)、[commands.py](commands.py) | 预检任务依赖，按顺序调用各模块 |
| [storage.py](storage.py) | 原图与运行记录 → 哈希、原子写入和缓存 |
| [geometry.py](geometry.py) | 原图尺寸 → 重叠窗口、坐标变换与扩边 |
| [knowledge.py](knowledge.py) | 图像卡和文字卡 → 索引、分角色检索和重合过滤 |
| [prompts.py](prompts.py) | 图像与参考证据 → 结构化提问、输出校验 |
| [adapters.py](adapters.py) | 三个本地模型 → 向量、JSON 回答及 DINO 查询 |
| [candidates.py](candidates.py) | 多尺度窗口与原始框 → 选窗、去重和合并排名 |
| [pipeline.py](pipeline.py) | 单图与运行选项 → 逐阶段产物与结果 |
| [detection.py](detection.py) | 单图及批量入口、参考日期限制 |
| [manual_input.py](manual_input.py)、[dataset.py](dataset.py) | 导入人工标注、分组、导出对比和 SFT 数据 |
| [training.py](training.py)、[training_options.py](training_options.py) | 校验及继承训练参数、训练投影或 LoRA |
| [checkpoints.py](checkpoints.py) | 优化步 → 原子发布的检查点 → 恢复权重、优化器和训练位置 |
| [evaluation.py](evaluation.py) | 已复核真值与系统产物 → 定位和检索指标 |
| [tests.py](tests.py)、[flowcharts.py](flowcharts.py) | 小型夹具或图定义 → 回归检查与可复现算法图 |
