# CONTRACT — 9 个实验方案的“预测框”统一推理

本文件是每个子任务的唯一契约。先完整阅读，再动手。

## 0. 目标

`D:\success` 下有 9 个实验方案（项目）。对**同一批图片**，用每个方案**自己的**推理方法各跑一次，
输出每张图的 top-5 预测框（及分数），供上层统一可视化与对比。

9 个方案：

```
AuroraAlign            (base, 数据高效局部视觉-语言对齐)
AuroraAlign-CDG        (跨模态双重差分)
AuroraAlign-CSDM       (common/specific 子空间解耦)
AuroraAlign-ECPR       (证据约束成对排序; D8 checkpoint)
AuroraAlign-HVRG       (分层视觉表征 + 结构化生成重排序)
AuroraAlign-MSP        (多尺度/文本原型?)
AuroraAlign-SP         (语义保持)
GeoAurora-VL           (几何约束)
GeoAurora-VL-v2        (几何正则 + 残差投影)
```

## 1. 运行环境（重要，违反会浪费很多时间）

- Python：`D:\success\.venv\Scripts\python.exe`（3.10，torch 2.5.1+cu124，transformers 4.57.1）
- **不要用 GPU**：另一进程正在占用显存做 embedding。`torch.set_num_threads(4)`，纯 CPU 打分即可
  （所有候选窗 embedding 都已缓存，打分只是 2048 维的小矩阵乘）。
- 该沙箱**禁止** PowerShell 通过管道捕获子进程输出：`& python xxx.py`、`python xxx.py`、
  `nvidia-smi` 这类调用会报 `Access to the path '\\.\pipe\...' is denied`。
  必须这样运行，再用 read 工具看输出文件：

```powershell
$py='D:\success\.venv\Scripts\python.exe'; $env:PYTHONUTF8='1'
Start-Process -FilePath $py -ArgumentList 'D:\success\predict_boxes_all_schemes\code\run_xxx.py' `
  -RedirectStandardOutput D:\success\tmp\_xxx.out -RedirectStandardError D:\success\tmp\_xxx.err `
  -NoNewWindow -Wait
Get-Content D:\success\tmp\_xxx.out; Get-Content D:\success\tmp\_xxx.err
```

- 只允许写 `D:\success\predict_boxes_all_schemes\` 和你自己的方案目录下的临时文件；
  其它方案目录**只读**。

## 2. 共享模块（先读代码）

`D:\success\predict_boxes_all_schemes\code\common_io.py` 提供：

| 函数 | 作用 |
|---|---|
| `load_candidates()` | 冻结候选表，返回 `(idx DataFrame, emb float32 N×2048)`，emb 已 L2 归一化 |
| `ImageWindows(idx)` | `.rows(image_id)` → 行号数组；`.boxes(image_id)` → (n,4) 框 |
| `load_images("A"/"B")` | 图片清单（含 `outer_fold`、GT 列） |
| `gt_boxes()` | image_id → GT 框（150 张） |
| `folds()` | image_id → outer_fold |
| `topk_boxes(boxes, scores, k=5, iou=0.3)` | 与各方案 `src/data/candidates.py` 完全一致的 NMS+top-k |
| `localisation_metrics(preds, gt)` | recall@k / pointing@k / mean_best_iou@5 |
| `write_predictions(...)` | 写标准 CSV |

**候选表就是各方案共用的那 354 张图的多尺度滑窗缓存**（small 64 / medium 110 / large 176，
50% 重叠），共 234 框/440×440 图；`load_candidates()` 的顺序 = small→medium→large，
`patches_*`（150 GT 图 + 60 负样本）→ `neg_windows_*`（其余 144 负样本）。

样板：`code/smoke_cdg_e3.py` 用 30 行复现了 CDG baseline E3 fold0 的
`recall@5_iou0.3=0.9737 / recall@1=0.7368 / mean_best_iou@5=0.4891`，
与 `AuroraAlign-CDG/results/phase0b/runs.csv` 中 E3/0/0 行**完全一致**。照这个写法做。

## 3. 两批图片

**Set A（split="A"，354 张，域内）**

图片清单 `data/images_A.csv`。已经缓存好候选窗 embedding。
要求 **out-of-fold**：`outer_fold == f` 的图片必须只由 **fold f 的 checkpoint** 打分
（即该图在 fold f 的 test split 里）。-- 只有 5 折齐全的方案才是 354 张全覆盖。

**Set B（split="B"，8 张，data 目录里从未编码过的新图）**

图片清单 `data/images_B.csv`；候选窗 embedding 由 `code/encode_setB.py` 生成：
`data/setB_windows_index.csv` + `data/setB_emb.npy`（列与 Set A 索引一致：image_id, patch_id,
scale, patch_size, stride, xmin, ymin, xmax, ymax）。若这两个文件还不存在，说明编码仍在跑，
先把 Set A 做完，再回来做 Set B（每 1–2 分钟检查一次文件是否出现，不要空转）。

Set B 的协议：用 **5 个 fold checkpoint 的分数平均**（`np.mean([scorer_i(z) ...], axis=0)`，
与 `AuroraAlign-ECPR/experiments/infer_all_images.py` 对新图的做法一致）。若方案只有单一模型
（不带 fold），直接用该模型。

## 4. 输出契约（必须严格遵守）

每个方案写两个文件：

```
D:\success\predict_boxes_all_schemes\preds\<scheme>_A.csv
D:\success\predict_boxes_all_schemes\preds\<scheme>_B.csv
```

用 `common_io.write_predictions(scheme=..., split="A"/"B", results={image_id: (boxes, scores)}, fold_of=...)`，
列：`scheme,split,image_id,rank,x0,y0,x1,y1,score,image_score,fold,seed`。
- `rank` = 1..5（已经过 IoU 0.3 NMS 的 top-5）
- `image_score` = 该图 top-1 分数（重复写 5 行）
- `fold` = 给这张图打分的 fold（Set B 写 -1）
- **每张图必须有 5 行**（除非该图候选窗少于此数）

## 5. 验证（硬性要求，杜绝造假）

1. **数值复现**：用你写的代码，对方案自己已保存的逐图预测做回归检查。例如
   `AuroraAlign-CDG/results/phase0b/predictions/E3/fold0_seed0.csv`，或
   `AuroraAlign-CSDM/predictions/topk_predictions.csv`，
   `AuroraAlign-MSP/predictions/topk_predictions.csv`。
   要求：同一 image_id 的 top-5 框完全一致（IoU 1.0）、分数差 |Δ| < 1e-3。
   把对比结果（命中几张、最大分数差）写进 notes。
2. **整集指标**：Set A OOF 全 354 张，用 `localisation_metrics` 算出
   `recall@1_iou0.3 / recall@5_iou0.3 / mean_best_iou@5`，与方案自己报告里的 OOF 数字对比
   （各方案 `reports/` 下的最终结论文档里都有）。误差应在 ±0.01 内；若不一致，写清楚原因。
3. 若某方案**根本无法复现**（缺权重 / 缺不可重建的中间产物），**不要编造**：
   在 notes 里写明缺什么、你尝试了什么、有哪些可信的替代（例如方案自己已存的逐图预测 CSV），
   并按契约输出你能诚实给出的那部分。宁可少一个方案，也不要假结果。

## 6. notes 交付物

```
D:\success\predict_boxes_all_schemes\reports\<scheme>_notes.md
```

必须包含（中文）：
- 选定的方法配置（config 名）+ 为什么是它（引用方案 README/reports 的原话位置）
- checkpoint 文件名 + sha256（`Get-FileHash`）
- 打分公式（一句话 + 关键代码位置）
- 数值复现结果表（复现 vs 方案记录）
- Set A OOF 指标表（你算的 vs 方案报告里的）
- Set B 是否完成、用的哪种协议
- 任何偏离、风险、未完成项

## 7. 完成后向父 agent 汇报

一段简洁中文汇报：方案名、选定配置、三个指标（复现值/报告值）、Set A/B 输出文件是否写全、
以及最重要的 1–2 条 caveat。不要粘贴大段代码或全文 notes。
