# 图文数据集 · 原始人工标签版

正负标签来自 `vortex_samples_old/` 中的初始人工标注。2,549 个人工涡旋框对应正例。从人工标为非涡旋的 2,990 张原图各取一张裁图作为反例。图像说明沿用图文数据集 v1。8 条涉及框外结构的说明改为仅描述紧裁图，和 Embedding 实际看到的范围一致。

## 文件

| 文件 | 用途 |
| --- | --- |
| `regions.jsonl` | 逐框图文、原始标签来源和图像路径 |
| `reviews.jsonl` | 按原图组织的合并清单，分别记录人工框标签和从整帧继承的标签 |
| `split.jsonl` | 项目分组清单，缺失事件号时按拍摄日期分组 |
| `embedding/train_embedding.jsonl` | Embedding 训练输入 |
| `embedding/val_embedding.jsonl` | 检索验证输入，可用于选择训练设置 |
| `embedding/test_embedding.jsonl` | 留出的检索评估输入 |
| `summary.json` | 标签与样本计数 |

旧格式有一帧只给出人工涡旋框。该框继承涡旋标签，整帧的 `complete` 记为 `false`。171 个没有形态家族的正例仍在图文索引中，项目现行的同形态对比配对会跳过这些框。

## 训练入口

```powershell
Set-Location 'D:\test\test2\code2'
$dataPath = 'D:\test\test2\涡旋形态知识库_程序版\图文数据集_v2_人工标签\embedding'
$runPath = 'D:\test\test2\涡旋形态知识库_程序版\embedding_人工标签_01'
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py --config .\aurora_qwen\candidate_retrain_local.toml train-embedding "$dataPath\train_embedding.jsonl" --out $runPath --epochs 1 --rank 4
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py --config .\aurora_qwen\candidate_retrain_local.toml evaluate-retrieval "$dataPath\val_embedding.jsonl" --embedding-adapter "$runPath\adapter" --out "$runPath\retrieval_val.json"
```

每条对比记录由查询图、匹配例和反例组成。图搜图使用两张对照图片，图搜文使用两段图片说明。训练时查询端只给图像。验证使用 `val_embedding.jsonl`，参数确定后可用相同命令评估 `test_embedding.jsonl`。
