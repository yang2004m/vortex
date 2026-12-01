# 图文数据集 · 逐图说明版（v4）

每条说明都是对着该张裁图目视写出的：先点名框里能辨认的亮带或亮区，写清它在框中的位置、走向、明暗和宽窄差别，再交代暗隙从哪一侧切入，最后落到具体哪一处接不上、为什么看不清（白亮饱和、对比不足、被框边截断、被暗隙遮住）。

两类样本用各自的形态语言：人工框出的涡旋写成「亮臂绕过暗心、向里收口、收口被谁挡住」的涡旋口吻；非涡旋裁图写成「平行、交叉、折返、断头、看不到向同一暗心回卷」的非涡旋口吻。两条都不贴标签，细节仍以图为准。

v3 的 5,539 条说明里有 5,255 条由程序按 40 种句式套写，同一个句子最多重复 1,124 次；本版全部 5,539 条逐图重写，不再按类别套用句式，也不写「S 形」「Z 形」这类整体形状代号。

## 文件

| 文件 | 用途 |
| --- | --- |
| `captions/captions.jsonl` | 逐图说明原文，`case_id` 与 `caption_zh`，按图号排序 |
| `regions.jsonl` | 每张裁图的说明、来源（`vision_v4`）和 v3 的来源记录（`caption_origin_v3`），其余字段沿用 v3 |
| `reviews.jsonl`、`split.jsonl` | 说明已同步到 `evidence`；人工标签、形态家族、分组与 v3 完全一致 |
| `embedding/` | 用同一配对规则重建的图搜图和图搜文输入，配对身份和分组与 v3 逐条相同 |
| `查看逐图说明.html` | 离线图鉴，可按图号、文件名或说明搜索，说明来源只有「逐图目视」 |
| `summary.json` | 覆盖量、说明长度分布、重复度和 Embedding 样本数 |
| `质检报告.md` | 覆盖、长度、重复度、类别口吻和 18 条目视抽检结果 |
| `build_v4.py` | 从 v3 的划分和标签重建本目录，只替换说明文字 |
| `说明生成规范_逐图版.md` | 逐图说明的写作规范（两类口吻、必写内容、禁用句式、长度） |

## 生成方式

裁图按 3×3 放大拼版（每格约 420 像素，带图号标签），逐版目视后为该版 9 张图各写一条说明，再合并成 `captions/captions.jsonl`。拼版、任务清单和中间结果保存在工作目录 `_caption_work/`，不属于数据集本身。

## 训练入口

```powershell
Set-Location 'D:\test\test2\code2'
$dataPath = 'D:\test\test2\涡旋形态知识库_程序版\图文数据集_v4_逐图说明\embedding'
$runPath = 'D:\test\test2\涡旋形态知识库_程序版\embedding_逐图说明_01'
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py --config .\aurora_qwen\candidate_retrain_local.toml train-embedding "$dataPath\train_embedding.jsonl" --out $runPath --epochs 1 --rank 4
& .\Qwen_Model_Kit\python.bat -B .\aurora_qwen\run.py --config .\aurora_qwen\candidate_retrain_local.toml evaluate-retrieval "$dataPath\val_embedding.jsonl" --embedding-adapter "$runPath\adapter" --out "$runPath\retrieval_val.json"
```

每条对比记录由查询图、匹配例和反例组成。图搜图使用两张对照图片，图搜文使用两段图片说明。训练时查询端只给图像；验证用 `val_embedding.jsonl`，参数确定后再用 `test_embedding.jsonl`。
