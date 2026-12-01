# data_last · 涡旋形态图文数据库

一个可以整体拷走的完整库：原图、人工框标注、5,539 条逐图说明、检索清单、图鉴和质检结果都在里面，图片全部用库内相对路径引用，换机器、换盘符不用改路径。

| 项目 | 数量 |
| --- | --- |
| 原图（440×440 jpg） | 5,475 帧 |
| 人工标注（含框坐标） | 5,475 份 |
| 裁图 | 5,539 张（人工涡旋框 2,549 + 非涡旋裁图 2,990） |
| 逐图说明 | 5,539 条，47–110 字，逐条不同 |
| 检索训练配对 | train 3,406 / val 658 / test 672 |
| 体积 | 约 351 MB、16,504 个文件 |

## 目录

```
data_last/
  查看逐图说明.html        离线图鉴，搜图号/文件名/说明，直接显示裁图
  README.md                本文件
  质检报告.md              覆盖、长度、重复度、类别口吻、18 条目视抽检
  说明生成规范_逐图版.md    说明的写作规范（两类口吻、必写内容、禁用句式）
  summary.json             计数与说明长度统计
  taxonomy.json            形态家族与复核状态
  captions/captions.jsonl  5,539 条说明原文（case_id + caption_zh）
  regions.jsonl            逐框清单：裁图、原图、标注、框、家族、状态、说明
  reviews.jsonl            按整帧组织的复核清单
  split.jsonl              训练划分清单（帧级，含 regions / candidate_reviews）
  embedding/               图搜图、图搜文配对（train/val/test）
  file_manifest.jsonl      13,499 个文件的 sha256 与字节数
  images/<帧号>/           原图 original.jpg、annotation.json、regions/ 裁图
  negative_crops/          非涡旋裁图（NEG*.png）
  tools/prepare_training.py 训练前把相对路径展开成绝对路径
```

## 看说明

双击 `查看逐图说明.html`，按图号（如 M00557、NEG01573）或说明里的词搜索。图鉴只列裁图，原图可在说明卡片的「原图」链接打开。

说明示例：

- 涡旋框 M00557：亮臂从左缘上方进来后在中部偏左折头向下，再沿下缘向右拉开，把中部那块横向暗心围在内侧，两处转折都亮到饱和，向右侧收口的一段被框边割掉。
- 非涡旋框 NEG01573：自左下角斜贯到右上角的仅此一条，中段最白最宽，两端都在框角处被截断；带子两侧是均匀的暗，暗里没有第二条平行跟随的亮痕，幅内也找不到弯回来的痕迹，只是单独一斜条。

## 用来训练

库内路径是相对的，训练程序按当前工作目录读图，所以先展开一次路径：

```powershell
Set-Location 'D:\test\test2\code2'
python -B 'D:\test\test2\data_last\tools\prepare_training.py'
```

会在 `data_last/training_ready/` 生成展开后的 `split.jsonl`、`reviews.jsonl`、`embedding/*.jsonl`（图片指向本机绝对路径）。

```powershell
$dataPath = 'D:\test\test2\data_last\training_ready\embedding'
$runPath  = 'D:\test\test2\data_last\embedding_run_01'
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py --config .\aurora_qwen\candidate_retrain_local.toml train-embedding "$dataPath\train_embedding.jsonl" --out $runPath --epochs 1 --rank 4
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py --config .\aurora_qwen\candidate_retrain_local.toml evaluate-retrieval "$dataPath\val_embedding.jsonl" --embedding-adapter "$runPath\adapter" --out "$runPath\retrieval_val.json"
```

搬动或改名 `data_last` 之后，重跑一次 `prepare_training.py` 即可。

## 数据约定

- `box` 为原图像素半开坐标 `[x0, y0, x1, y1]`。
- `status`：`supports_vortex`（人工涡旋框）或 `other_shape`（非涡旋裁图）。
- `caption_source` 全部为 `vision_v4`，`caption_origin_v3` 记录该条在 v3 里的说明来源。
- `shape_observation` 沿用 v3 的程序形态分类，仅作筛选标签，说明文字不依赖它。
- 说明由目视裁图撰写：涡旋框按涡旋口吻写（亮臂、暗心、收口），非涡旋框按非涡旋口吻写（平行、折返、断头、无共同卷心）。

## 完整性

`file_manifest.jsonl` 给出 13,499 个文件（原图、标注、裁图）的 sha256 和字节数，可用于校验拷贝是否完整。图鉴与 `regions.jsonl`、`split.jsonl`、`embedding/` 的路径已全部核对存在。
