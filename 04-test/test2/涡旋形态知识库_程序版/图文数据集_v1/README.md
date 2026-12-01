# 极光截图图文数据集

这份清单覆盖 2,549 个原人工涡旋选区和 2,990 个从原标记非涡旋帧中抽取的候选区。每张裁图有一条中文观察说明。两份源清单、原图、裁图和原始人工标注由本目录的相对路径引用。

## 主要文件

| 文件 | 用途 |
| --- | --- |
| `regions.jsonl` | 每张裁图一条记录，用 `crop` 和 `caption_zh` 读取图文对，用 `image`、`box` 和 `context_box` 回看原图 |
| `reviews.jsonl` | 兼容项目的合并复核清单，说明已写入 `caption_zh` 和原先空白的 `evidence` |
| `visual_overrides.jsonl` | 本次核看实图后补写的说明，附裁图 SHA-256 |
| `summary.json` | 覆盖数、说明来源、像素判读类型和复核状态 |
| `build_evidence.py` | 用同一规则重建清单，依赖 NumPy、Pillow 和 SciPy，运行时需能读取工作区中的旧目视参照和项目图像卡 |

## 说明来源

- `current_visual_review` 来自本次对具体裁图的目视观察。
- `original_visual_review` 来自旧图鉴的目视参照，按图号、框坐标和裁图哈希核对。
- `project_visual_card:编号` 来自项目的历史图像卡，原图哈希和框坐标均与当前记录一致。
- `pixel_measurement` 来自该裁图的灰度分布和亮区测量。只有走向或中段偏弯在多个灰度阈值下稳定时才写入形状。难以确定的裁图保留亮暗、位置或饱和程度说明。

旧涡旋选区的文字完整保存在 `pre_review_hint`。其中 163 条有历史目视参照，其他旧说明多由形态初分类模板生成。来源字段说明文字怎样得到。复核状态 `status` 单独保存。

## 用于复核与训练

用 `regions.jsonl` 的图文记录做相似度检查时，文件路径相对本目录。人工复核时使用 `reviews.jsonl`，在 `regions` 或 `candidate_reviews` 中核对图像、编辑 `evidence` 并填写 `status`。只有完成判读的正例和反例才进入对应的监督样本。

从含 `aurora_qwen` 的项目目录运行 `split-data`，输入本目录的 `reviews.jsonl`，再运行 `prepare-training`。对比样本需要不同观测组的正向例和困难反例。同组事件的各图像版本应在同一划分。开发阶段如缺少真实事件编号，可在分组时使用 `--night-proxy`。
