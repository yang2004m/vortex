# 涡旋形态知识库 · 程序版

这个副本按 **形态家族**和**复核状态**组织样本。原图、人工标注 JSON 和原始裁图均保存在 `samples/`。现有证据说明和局限保存在 `pre_review_hint`，可按图号回查原图像素和人工框。旧十类代号只保留在历史提示和映射中。

## 文件

| 路径 | 用途 |
| --- | --- |
| `samples/` | 5,475 张原图、5,475 份人工标注和 2,549 张原始裁图，保留相对路径和文件字节 |
| `regions.jsonl` | 按 M 图号查原图、裁图、人工框、周边框、形态家族和原有证据说明。此文件记录导出时状态 |
| `reviews.jsonl` | 按整帧组织的复核清单。修改该文件或同目录下的工作副本，再导入训练 |
| `taxonomy.json` | 六个形态家族、四种复核状态，以及由旧十类到形态家族的映射 |
| `visual_references.jsonl` | 163 条历史助手目视参照及其原始判读 |
| `file_manifest.jsonl`、`summary.json` | 已校验的样本文件哈希和统计 |
| `export_image_cards.py` | 将人工指定的正例和易混反例导出为推理程序支持的图像卡格式 |

## 复核规则

- `morphology` 的初始值来自旧类所属家族，复核时可以修正。旧 F00 的家族留空。
- `status` 初始为 `pending`。人工复核后填写 `supports_vortex`、`other_shape` 或 `insufficient`，并在 `evidence` 写明本图可见的依据。
- `source_user_is_vortex` 和 `source_user_complete` 保留原来的整图标记。当前复核流程的 `complete` 初始为 `false`。核完一整帧及其目标后才设为 `true`。
- `box` 为原图像素半开坐标 `[x0,y0,x1,y1]`。有可靠观测事件编号时填入 `event_id`。文件名日期已提取到 `date`。

## 输入训练程序

在包含 `aurora_qwen` 的项目目录运行以下命令。当前工作区的项目目录是 `D:\test\test2\code1`。参数 `--night-proxy` 适用于缺少真实事件编号的开发分组。有观测日志时可用 `--event-map` 提供真实事件编号。

```powershell
$kb = '..\涡旋形态知识库_程序版'
$config = '.\aurora_qwen\runs\grouped_validation_10x4_01\data\config.toml'
python -B -m aurora_qwen --config $config split-data "$kb\reviews.jsonl" --night-proxy --out "$kb\split.jsonl"
python -B -m aurora_qwen --config $config prepare-training "$kb\split.jsonl" --out "$kb\training"
```

初始清单可以完成分组和格式检查。生成可用训练样本需要人工填写复核状态与证据。图片匹配训练还需要跨组同家族正例和可对照的反例。

## 导出推理参考图

在 `reviews.jsonl` 的 `regions[]` 中为选中的样本填写 `reference_grade`。`strong` 用于状态为 `supports_vortex` 的正向参考，`contrast` 用于状态为 `other_shape` 的易混反例。每张参考卡需要填写 `evidence`，可另填 `counterevidence` 和 `context_rule`。

```powershell
python -B "$kb\export_image_cards.py" --out "$kb\image_card_export"
```

导出目录内有 `image_cards.jsonl`、紧裁图和周边图。使用单独的运行配置，将 `[paths]` 下的 `image_cards` 指向导出的清单即可检索这些参考图。导出和训练目录使用新路径。

## 图文数据集

`图文数据集_v4_逐图说明/` 是当前使用的训练数据：5,539 条说明逐图目视撰写，涡旋框与非涡旋框使用各自口吻，划分和配对与 v3 相同，重建只替换说明文字。旧的 v1、v2、v3 保留作对照。用法见该目录下的 `README.md`，质检结果见 `质检报告.md`。
