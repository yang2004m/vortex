# 迁移到 test3 的复制清单

源目录为 `D:/test/test2`，目标目录为 `D:/test/test3`。以从原始人工标注重新生成数据、训练 Embedding 或 Instruct、运行单图和批量检测、完成评估为迁移范围。下表中的相对路径在两个目录里保持一致。核对后，运行文件共 **50,346 个，约 18.41 GiB**，另有两份使用文档待整理后放入目标目录。

## 1. 复制清单

| 内容 | 从源目录选择 | 用途 |
| --- | --- | --- |
| 原图与人工标注 | `vortex_samples_old/<每个样本>/annotation.json`，以及该标注的 `original_path` 指向的原图 | 已核对 5,475 张 `original.jpg` 和对应的 5,475 份标注。保留样本子目录，程序从中读取人工框及正负标签并现场裁剪。 |
| 统一入口与配置 | `code2/run_project.bat`、`code2/项目配置.toml` | 日常从批处理启动，任务、模型、数据和超参数在 TOML 中设置。 |
| 主程序 | `code2/aurora_qwen/` 第一层的全部 `*.py`，加上 `config.toml` 和 `requirements-train.txt` | 主流程、数据准备、训练、检测、评估和自测。`config.toml` 供底层命令与自测使用，`requirements-train.txt` 供重装 PEFT 时使用。 |
| Python 运行环境 | `code2/Qwen_Model_Kit/python.bat`、`code2/Qwen_Model_Kit/python/` | 保留便携解释器、`overlay/`、`Lib/`、`Library/` 和 DLL。PyTorch、Transformers、BitsAndBytes 及图像处理依赖在这里。 |
| 训练依赖 | `code2/aurora_qwen/cache/python-deps/` | 这里是现用的 PEFT 库，`run.py` 会从该位置加载。 |
| Qwen 模型加载代码 | `code2/Qwen_Model_Kit/examples/qwen_core.py` | 主程序用它加载两个 Qwen 模型。 |
| Embedding 底模 | `code2/Qwen_Model_Kit/models/Qwen3-VL-Embedding-2B/` | 保留本地权重、分词器、模型配置和 `scripts/qwen3_vl_embedding.py`。 |
| Instruct 底模 | `code2/Qwen_Model_Kit/models/Qwen3-VL-4B/` | 保留权重分片、分片索引、处理器及模型配置。 |
| Grounding DINO 底模 | `code2/aurora_pilot/models/grounding-dino-tiny-a2bb814d/` | 保留模型权重、配置和分词器，供双分支检测。 |
| 形态知识库 | `code2/auroral_knowledge_base/manual_shape_kb/` 下的 `taxonomy.json`、`regions.jsonl`、`morphology_references.jsonl` | 导入原数据时复用形态类型和已匹配的目视说明。 |
| 检测图像卡 | `code2/auroral_knowledge_base/expansion_03/image_cards.jsonl` 和其中 `files.tight`、`files.context` 指向的 186 张图片 | 93 张卡各用两张图，其中 `reference_pack_v1/cases/` 下有 136 张，`expansion_03/cases/` 下有 50 张。两处被引用的图片都按原相对路径复制。 |
| 检测文字卡 | `code2/auroral_knowledge_base/cards.jsonl`、`cards_context.jsonl`、`expansion_03/text_cards.jsonl` | 检测使用的形态判读规则与观测背景。 |

按目录复制运行环境和底模时，可跳过 `__pycache__/`、`*.pyc`、`*.pyo`、`.cache/` 与 `.git/`。模型目录中的权重、模型配置、处理器和分词器作为一整套保留。`code2/aurora_qwen/cache/` 仅选上表中的 `python-deps/`。三套底模合计约 12.90 GiB，便携 Python 约 5.21 GiB，原图和标注约 301 MiB。

使用资料随新项目附上 `极光涡旋系统使用手册.md` 和 `从原始数据开始.md`。实际迁移时，在目标副本中把启动示例改为 `D:/test/test3/code2`，并处理指向旧 v3 或历史核验结果的链接。

## 2. 排除的历史内容

| 源目录或文件 | 处理方式 |
| --- | --- |
| `核验_20261127/`、`code2/aurora_qwen/runs/`、`code2/aurora_pilot/runs/`、旧 `code2/aurora_qwen/data/` | 排除试跑结果、旧清单、日志、报告和历史适配器。 |
| `涡旋形态知识库/`、`涡旋形态知识库_程序版/`、相关 `.rar` | 排除旧库、旧 v3 清单、批量裁图、可视化页面及归档。新训练清单会从原图、人工标签与当前运行知识库重建。 |
| 根目录旧 `auroral_knowledge_base/` 与 `code2/auroral_knowledge_base/` 中的历史内容 | 当前配置使用的形态记录、文字卡和卡片图片已在第 1 节列出。 |
| 原样本中的标框预览、裁切图及其他附件 | 按 `annotation.json` 和 `original_path` 选取输入。 |
| 检索 `.npz` 缓存、试跑测试目录、旧实验配置、远程运行资料 | 排除。首次动态检索时会用当前模型和参考卡重建索引。 |

此清单以原始人工标签和当前运行知识库为准。若以后需要逐字复现旧 v3 的专有逐图说明，需要单独留存对应的 v3 文件。

## 3. 迁移完成后如何确认

保留相对目录结构时，`项目配置.toml` 中现有的模型、原始数据和知识库相对路径可直接指向 test3。第一次在新目录运行下列检查，确认导入、分组和导出路径都指向新工作区。

```powershell
Set-Location 'D:\test\test3\code2'
.\run_project.bat --check
```

随后可用自带 Python 运行程序自测，检查 LoRA 接口和小样本流程。

```powershell
.\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py self-test --lora-interface
```
