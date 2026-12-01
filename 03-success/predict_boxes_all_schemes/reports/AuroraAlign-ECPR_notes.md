# AuroraAlign-ECPR — 统一预测框 notes

> 方案目录：`D:\success\AuroraAlign-ECPR`；scheme id：`AuroraAlign-ECPR`
> 代码：`D:\success\predict_boxes_all_schemes\code\run_ecpr.py`（CPU，`torch.set_num_threads(4)`，未用 GPU，整轮 12.3 s）
> 输出：`preds\AuroraAlign-ECPR_A.csv`（354 图 × 5 行 = 1770 行）、`preds\AuroraAlign-ECPR_B.csv`（8 图 × 5 行 = 40 行）
> 机器可读的全量检查结果：`reports\_ecpr_checks.json`

---

## 0. 一句话结论（先看这条）

**ECPR 没有自己的框回归器。它的定位能力 = D8 = `AuroraAlign-CDG` baseline E3（同权重、同分、同后处理）。**
ECPR 的贡献层（4B 成对教师 → Bradley–Terry 图排序 → 门控，即 `runs_v2`）只在 D8 已经选出的 **top-10 候选**里重排，
不产生新的框；本方案交付的 `preds\AuroraAlign-ECPR_*.csv` 因此与 CDG baseline E3 逐图同框同分（见 §4，81352/81352 候选分差 <1e-3），
差别只在**协议与门控**（ECPR 用 5 折 OOF + 图排序门控；CDG 用 5 折 OOF 直接取 top-5）。

---

## 1. 选定配置与依据

| 项目 | 值 | 出处 |
|---|---|---|
| 打分模型 | **D8**（非语言类原型基线，`ClassPrototypeModel`） | `src/models/d8.py`（第 1 行 docstring："D8 non-language prototype baseline loaded from the audited CDG checkpoints."） |
| 候选配置 | `configs/data.yaml`：`scales: [small, medium, large]`、`nms_iou: 0.3`、`topk: 5` | `AuroraAlign-ECPR/configs/data.yaml` |
| 评估配置 | `configs/evaluation.yaml`：`primary_metric: recall@5_iou0.5`、`recall_k: [1,5]`、`iou_thresholds: [0.1,0.3,0.5,0.75]`、`nms_iou: 0.3` | `AuroraAlign-ECPR/configs/evaluation.yaml` |
| 新图协议 | 5 折 checkpoint 分数平均 + 65 窗（medium 110/55 + large 176/88）+ NMS 0.3 top-5 | `experiments/infer_all_images.py`（第 1–6 行 docstring：「65 windows/image … five-fold D8 checkpoints are ensembled」）、`reports/all_images_inference.md` |
| 不采用 v2 的原因 | v2 是图排序/门控，不产框 | `configs/proposals.yaml`（`primary_top_n: 10`, `selection: D8_score`）、`README_V2.md`（"每个当前评估折用同一个 D8 checkpoint 为其验证和测试图生成候选"）、`reports/FORMAL_V2_RESULTS.md` |

关键原话（`README.md`）：

> - **D8: CDG E3 seed 0 checkpoints**, five folds, read-only.
> - Embedding: **frozen 2B caches copied from the audited HVRG/CDG pipeline**; no re-encoding with a different instruction.
> - G0 行：`354 images = 150 pos + 204 neg, 81,352 candidates, 112 texts; D8 five-fold R@5@0.5 = 0.4760`

因此"选定配置"就是 **D8 + 五折 OOF + `topk_boxes(k=5, iou=0.3)`**，没有任何替代超参可选（该方案不存在第二个框模型）。

---

## 2. Checkpoint 与 sha256

本机 `AuroraAlign-ECPR\checkpoints\D8\` **只有** `fold{0..4}_seed0.provenance.json`，**没有 .pt**。
每个 provenance 里的 `checkpoint_sha256` 与 `AuroraAlign-CDG\checkpoints\baseline\E3\fold{0..4}_seed0.pt`
的 sha256 五折逐一相同，`src/models/d8.py` 也写明权重来自 "the audited CDG checkpoints"，故直接精确加载 CDG E3 的 .pt。

| fold | 加载的权重文件 | sha256（Get-FileHash / hashlib 一致） | ECPR provenance 记录 | 一致 | provenance 里的 method / best_epoch |
|---|---|---|---|---|---|
| 0 | `AuroraAlign-CDG\checkpoints\baseline\E3\fold0_seed0.pt` | `d09d4d175627d5a4274d322f010ed9a4258e933c01e31d7a486a62acee13212d` | 同 | ✅ | E3 / 29 |
| 1 | `…\E3\fold1_seed0.pt` | `17aa31e610f5734c6b5a9ddfe0a41421f659b9669177619cdaecc08a1cec02dc` | 同 | ✅ | E3 / 39 |
| 2 | `…\E3\fold2_seed0.pt` | `83c4f6f90919f4d59a929efd388a5301e045cb0d3856d0166417ace27e49c1eb` | 同 | ✅ | E3 / 29 |
| 3 | `…\E3\fold3_seed0.pt` | `60b135ec3f02a9da4608c1ac8f57a02f49f0b2f8af8fd834cc545592c08ac80d` | 同 | ✅ | E3 / 69 |
| 4 | `…\E3\fold4_seed0.pt` | `8f1f14e6be65e693498358fb8c031fec243b462f8ebb13f70baf518f9f60850d` | 同 | ✅ | E3 / 9 |

- `run_ecpr.py` 在**加载权重之前**用 hashlib 复核这 5 个 sha256（不一致立即 `SystemExit`），所以上表是运行时校验结果，不是抄来的。
- provenance 的 `checkpoint_metadata` 还记录 `lr=3e-4`、`lam=0.0`、`n_params.image_adapter=1,051,393`、`n_params.class_prototypes=4,096`，与 `ClassPrototypeModel(dim=2048, hidden=256)` 的参数量吻合。
- Set A 五折覆盖：68 / 73 / 73 / 73 / 67 图（正样本 38 / 38 / 31 / 17 / 26 = 150），与 ECPR 自己 `results/phase11/folds.csv` 的 `n_pos` 完全一致。

---

## 3. 打分公式

一句话：**`score(z) = h·p̂ − h·n̂`，其中 `h = l2n(z + γ·fc2(gelu(LN(fc1(z)))) )`，`p̂ / n̂` 是 L2 归一化的正/负类原型**（余弦差，越大越像涡旋；因为 `h`、`p̂`、`n̂` 都是单位向量，分数落在 [−2, 2]）。

代码位置：

- 方案原实现：`AuroraAlign-ECPR/src/models/d8.py:26-29`（`D8Scorer.score`：`h, pos, neg = self.model(z)` → `(h @ pos - h @ neg)`），模型定义 `src/models/adapters.py:72-87`（`ClassPrototypeModel.forward`）。
- 本次复刻：`predict_boxes_all_schemes/code/run_ecpr.py::d8_scorer()` + `score_model()`，逐行照抄，只把 `p["d8_checkpoints"]`（Linux 绝对路径，本机不存在）换成 CDG E3 的 .pt 路径；`torch.load(..., map_location="cpu", weights_only=False)`、`model.eval()`、`torch.no_grad()` 与原实现一致。
- 后处理：`common_io.topk_boxes(k=5, iou=0.3)`，NMS 实现与各方案 `src/data/candidates.py` 的 `nms/topk_boxes` 逐行同构（已由 §4 的 top-5 全等证明）。

---

## 4. 数值复现（严格）：对 CDG E3 的逐折预测文件

对比对象：`AuroraAlign-CDG\results\phase0b\predictions\E3\fold{0..4}_seed0.csv`（每行 = 一个候选窗的分数，含 `top_k_after_nms` 标记）。

| fold | CSV 行数 | 图数 | 我的分数与它一致（\|Δ\|<1e-3） | 最大 \|Δscore\| | NMS top-5 框完全一致（IoU=1.0） |
|---|---|---|---|---|---|
| 0 | 15,637 | 68 | 15,637 / 15,637 | 9.1e-06 | 68 / 68 |
| 1 | 16,769 | 73 | 16,769 / 16,769 | 9.9e-06 | 73 / 73 |
| 2 | 16,766 | 73 | 16,766 / 16,766 | 1.2e-05 | 73 / 73 |
| 3 | 16,784 | 73 | 16,784 / 16,784 | 2.0e-05 | 73 / 73 |
| 4 | 15,396 | 67 | 15,396 / 15,396 | 7.4e-06 | 67 / 67 |
| **合计** | **81,352** | **354** | **81,352 / 81,352** | **2.0e-05** | **354 / 354** |

- 最大 top-5 分数差 **1.7e-05**（CSV 里 float 存储的舍入），远优于契约要求的 `|Δ|<1e-3`。
- 结论：**完全复现**（框 IoU=1.0，分数差 <1e-3），与契约 §2 样板 `smoke_cdg_e3.py` 的 fold0 结论一致（`recall@5_iou0.3=0.9737 / recall@1=0.7368 / mean_best_iou@5=0.4891`，我这次三者也分别得到 0.9737 / 0.7368 / 0.4891）。

### 4b. 与 ECPR 自己的 `data_inference` 的对照（非严格，仅定性）

`D:\success\data_inference\predictions.csv`（15,763 图 × 65 窗，5 折平均）与 Set A 的 **354/354 图全部重叠**，是可用的独立对照，但**两种差异**必须分开看：

| 分组 | 图数 | top-1 框相同 | top-5 框全同 | 每图 max\|Δscore\| 的中位数 | 最大 \|Δ\| | max\|Δ\|<0.05 的图 | max\|Δ\|>1 的图 |
|---|---|---|---|---|---|---|---|
| 同文件（204 张非 GT 图） | 204 | 202 | 182 | 0.019 | 0.318 | 157 | 0 |
| `boxed/` 副本（150 张 GT 图） | 150 | 49 | 1 | 2.78 | 3.98 | 13 | 113 |

- 第一组的输入像素与 Set A 相同（该组 `relative` 不含 `/boxed/`；抽查 `h_N20061125G214310`、`c_N20031222G163212`、`h_N20031222G135831` 等，`Get-FileHash` 与 Set A 路径完全一致），65 窗也是我 234 窗候选表的子集，所以同一窗口的分数应相同；
  实测"每图 top-5 中最大的分数差"中位数 0.019、最大 0.318，属"同一 2B 编码器在另一台 GPU/另一批次上重新编码"的浮点级差异，**没有一张图 >1**。这一组是有效的独立佐证。
- 第二组的差异**不是协议差异**：`data_inference` 对这 150 张 GT 图读的是
  `真实图片与人工框_150张_20261111/boxed/<id>.jpg`（GT 矩形已经画进像素），而 Set A 用的是 `.../images/<id>.jpg`。
  输入图像本身就不同，所以分数不可比（113/150 的 |Δ|>1）；不能据此判断谁对谁错。
- 另外核对了 `predictions/all_images/0/c_N20031222G135831.json`（方案保留下来的唯一逐图 JSON）与 `data_inference/predictions.csv` 的对应行：**逐字段完全一致**，说明 `predictions.csv` 是该次全量推理的忠实汇总，不是错行拼装。
- 结论：`data_inference` 只能做"整体行为是否一致"的定性检查（65 窗粗协议 + 5 折平均 + 部分图用了画框图，框自然不完全一样）；**严格复现以 §4 的 CDG E3 逐折文件为准**。

---

## 5. Set A OOF 指标（354 图，正样本 150）

`outer_fold == f` 的图只用 fold f 的 D8 打分。指标定义与 `common_io.localisation_metrics`（= 方案 `src/evaluation/metrics.py`）一致。

### 5.1 契约要求的三个指标（阈值 0.3，150 张正图一起 pooled）

| 指标 | 我算的 | 方案报告（同协议可比值） | 差 |
|---|---|---|---|
| `recall@1_iou0.3` | **0.7200** | — （方案只报 @0.5；见 5.2） | — |
| `recall@5_iou0.3` | **0.9533** | — （方案只报 @0.5） | — |
| `mean_best_iou@5` | **0.5081** | 0.5088（phase11 汇总，宏平均口径） | −0.0007（口径差异，见 5.3） |
| `recall@1_iou0.5` / `pointing@1` | 0.3533 / 0.8400 | — | — |
| `recall@5_iou0.5` / `pointing@5` | 0.4600 / 0.9867 | 0.4760（宏平均口径） | −0.016（口径差异，见 5.3） |

### 5.2 逐折对比（这是最强证据：五折逐折 Δ 全为 0）

| fold | n_pos | 我的 R@5@0.5 | ECPR `phase0/d8_baseline.csv` | Δ | 我的 R@1@0.5 | ECPR `phase11/folds.csv` | Δ |
|---|---|---|---|---|---|---|---|
| 0 | 38 | 0.3158 | 0.3158 | **0.0000** | 0.2895 | 0.2895 | **0.0000** |
| 1 | 38 | 0.5000 | 0.5000 | **0.0000** | 0.3421 | 0.3421 | **0.0000** |
| 2 | 31 | 0.4194 | 0.4194 | **0.0000** | 0.3548 | 0.3548 | **0.0000** |
| 3 | 17 | 0.5294 | 0.5294 | **0.0000** | 0.2941 | 0.2941 | **0.0000** |
| 4 | 26 | 0.6154 | 0.6154 | **0.0000** | 0.5000 | 0.5000 | **0.0000** |
| 宏平均 | 150 | **0.4760** | 0.4760 | **0.0000** | **0.3561** | 0.3561 | **0.0000** |

`mean_best_iou@5` 逐折：0.4891 / 0.5006 / 0.5158 / 0.4988 / 0.5438，与 `phase0/d8_baseline.csv` 五折**逐位相同**（Δ=0.0000）。

### 5.3 为什么 pooled ≠ 方案汇总（不是误差，是平均口径）

- 方案的 `results/phase11/summary.csv` 是**五折宏平均**（先算每折再平均）；我上面的 5.1 是 **150 张图 pooled**（每张权重相同）。
  宏平均结果：R@5@0.5 = 0.4760、R@1@0.5 = 0.3561、mean_best_iou@5 = 0.5096。
- 方案汇总写 mean_best_iou@5 = **0.5088**，与我的宏平均 0.5096 差 0.0008，原因在方案内部：
  `phase11/folds.csv` 的 D8 fold3 `mean_best_iou@5 = 0.4946`，而它自己 `phase0/d8_baseline.csv` 的 fold3 是 `0.4988`（我用全 230 窗候选复现得到 0.4988，与 phase0 一致）。
  phase11 的代码是从 `proposals/top10_candidates.csv` 取候选再算 top-5（`experiments/phase11_full_cv.py:38,65`；该中间文件现已不在本地），fold3 因此差 0.0042；这是最可能的原因。该 0.0042 传导到五折均值即 0.0008。
- 无论哪种口径，`recall@1/@5@0.5` 都与方案报告**完全一致**，`mean_best_iou@5` 差 ≤0.0008（≪ 契约 ±0.01）。

### 5.4 未复现的指标

- **FPR**：方案的 FPR 依赖"内层验证集上 `select_threshold_f1` 选阈值"（`evaluation.yaml: threshold: inner_val_f1`），需要 `data/splits/inner_folds.csv` + `date_group` 的完整内层流程；它不是契约三指标之一，本轮未复现。方案内部两处 FPR 也不一致（`phase0` 0.30/0.3143/0.2381/0.2321/0.1463 vs `phase11` 0.40/0.40/0.50/0.8393/0.0，因为阈值不同），故未纳入对比。

---

## 6. Set B（8 张从未编码过的新图）

**已完成**，协议与 `experiments/infer_all_images.py` 对新图的做法一致：

- 候选窗：`data\setB_windows_index.csv` + `data\setB_emb.npy`（64/110/176 三尺度，50% 重叠，共 4,410 窗）；
- 打分：`score(z) = mean_{f=0..4} (h_f·p̂_f − h_f·n̂_f)`，即 **5 折 checkpoint 分数平均**（`infer_all_images.py:138` 的 `np.mean([sc.score(z) for sc in scorers], axis=0)`）；
- 后处理：NMS 0.3 取 top-5；CSV 里 `fold = -1`。

| image_id | 窗数 | top-1 框 | top-1 分数 |
|---|---|---|---|
| B01_data1_001 | 234 | (110, 165, 220, 275) | 1.9882 |
| B02_data11_20031222 | 234 | (165, 165, 275, 275) | 1.9947 |
| B03_tscam_train1 | 234 | (110, 165, 220, 275) | 1.9882 |
| B04_tscam_val0 | 234 | (256, 160, 320, 224) | −1.9651 |
| B05_yrs_radial | 331 | (256, 224, 320, 288) | 1.9913 |
| B06_yrs_arc | 331 | (220, 110, 330, 220) | 1.9905 |
| B07_event_20180324 | 1,406 | (440, 495, 550, 605) | 1.8414 |
| B08_event_20180324b | 1,406 | (440, 495, 550, 605) | 0.9220 |

两点说明：

1. **B01 与 B03 是同一张图**：`data\1\001.jpg` 与 `data\Aurora-tscam调整后\train\1\c_N20031219G033143.jpg` 的 sha256 完全相同（`BE2A35C6…`，59,892 B），所以两者 top-5 与分数逐位相同；Set B 实际只有 **7 张不同图像**。这属于清单构建问题，未改动清单，仅在此披露。
2. **B04 的 top-1 分数为负（−1.965）**：该图所有候选窗都被 D8 判为非涡旋（它是 `val/0` 负类目录的图），top-5 只是"最不像负类"的 5 个窗，分数为负属正常输出，不代表失败。

---

## 7. ECPR v2（`runs_v2/formal-v2-20261115`）与 D8 的关系（如实说明）

**v2 不是第二个框回归器：它的候选池完全来自 D8 选出的 top-10，重排只改变这 10 个窗的顺序与分数尺度，不会给出 D8 之外的框。** 依据：

- `configs/proposals.yaml`：`primary_top_n: 10`、`selection: D8_score` —— 候选池由 **D8 分数**选出 top-10；
- `README_V2.md`："每个当前评估折用同一个 D8 checkpoint 为其验证和测试图生成候选，禁止拼接其他折 OOF 候选"；
- v2 的产物（`runs_v2/formal-v2-20261115/fold0/val/`）里的 `predictions.json` 确实带 boxes，但那是**同一个 top-10 候选池内的重排结果**
  （逐条含 `method` ∈ {D8, BT, win_count, BT+D8} 与 z-score 重标定后的 `image_score`），候选池本身完全由 D8 选出；
- `reports/FORMAL_V2_RESULTS.md` 的 v2 全部指标都是"同一 Top10 候选池、NMS=0.3、IoU≥0.5"下的重排 R@5：**D8 14/28 = 50.00%，BT+D8(mu=10) 12/28 = 42.86%，纯 BT 11/28 = 39.29%，归一化胜率 13/28 = 46.43%**，教师门控未过（`stopped_gate`），只跑完 fold0 验证折（67 图 = 28 正 + 39 负，9,648 次教师比较）。

因此：

- 本方案交付的框 = **D8 的框**（= CDG **baseline E3** 的框，逐图同框同分）；v2 的"证据约束成对排序"在本数据上没能超过 D8，也没有产生独立的框输出；
- 注意区分：ECPR 与 CDG **baseline E3** 必然完全相同（同权重），但与 CDG **方案自身的主配置**（若 CDG 组交付用的是它的差分主模型，而非 E3 基线）会不同。
  本方案交付的是 ECPR 自己声明的 D8，不冒充 CDG 主模型；
- ECPR 相对 CDG baseline 的真正差别是**协议/门控**：多折 OOF 保持一致（Set A 用 fold f 打分）、新图用 5 折平均、以及在其之上的教师图排序与门控框架（未通过）。

---

## 8. 文件与可复现性

| 交付/产物 | 路径 | 说明 |
|---|---|---|
| 代码 | `predict_boxes_all_schemes\code\run_ecpr.py` | 单脚本：校验 checkpoint → 五折打分 → Set A OOF → 三项检查 → Set B → 写 `reports\_ecpr_checks.json` |
| Set A | `predict_boxes_all_schemes\preds\AuroraAlign-ECPR_A.csv` | 354 图 × 5 行 = 1770 行，`fold` = 该图 outer_fold，`seed`=0 |
| Set B | `predict_boxes_all_schemes\preds\AuroraAlign-ECPR_B.csv` | 8 图 × 5 行 = 40 行，`fold` = −1 |
| 检查记录 | `predict_boxes_all_schemes\reports\_ecpr_checks.json` | 5 个 checkpoint 的 sha256、逐折复现表、data_inference 分组统计、Set B 逐图 top-1 |
| 复现命令 | `Start-Process -FilePath D:\success\.venv\Scripts\python.exe -ArgumentList 'D:\success\predict_boxes_all_schemes\code\run_ecpr.py' -RedirectStandardOutput … -RedirectStandardError … -NoNewWindow -Wait` | 纯 CPU，12.3 s，`torch.set_num_threads(4)` |

CSV 列严格按契约：`scheme,split,image_id,rank,x0,y0,x1,y1,score,image_score,fold,seed`；每图恰好 5 行（无候选数不足的图）；
`rank=1` 分数最高、`image_score` 等于该图 top-1 分数（已逐图校验 0 例违例）。

---

## 9. 偏离、风险与未完成项

1. **权重不在本机**：`checkpoints\D8\*.pt` 缺失，只有 provenance。用 CDG E3 的同名 .pt 精确加载，并由脚本运行时校验 sha256 与 provenance 逐折相同（§2）。
   残余风险：provenance 自称 `"evidence_type": "reconstructed_from_original_code_split_metadata_and_training_log"`（即该 JSON 本身是事后重建的）。但（a）五个哈希与 CDG E3 权重逐一相同；（b）`d8.py` docstring、`README.md` 都明确指向 CDG E3；（c）用该权重可 100% 复现 CDG 的 81,352 条候选分与 354 图 top-5——三点互相印证。
2. **与 CDG baseline E3 完全同框同分是预期行为**，不是"抄了一份"。理由见 §0/§7；若上层需要各方案互不相同的框，ECPR 与 CDG 的 **E3 基线**必然同框（ECPR = CDG E3 + 未通过门控的图排序层）。
   实测：CDG 组交付的 `preds\AuroraAlign-CDG_A.csv` 分数区间是 0.081–0.700，与我这份（−2…2）不同，说明他们用的是 CDG 的差分主模型而不是 E3 基线；因此 ECPR ≠ CDG 那一行，而 ECPR ≡ CDG E3 基线（我的 top-5 与 `results/phase0b/predictions/E3/*` 100% 一致）。
3. **FPR 未复现**（非契约指标，需要内层验证集的阈值选择流程）；方案内部两处 FPR 本身也不一致（§5.4）。
4. **`data_inference` 只能做定性对照**：其 65 窗协议粗于正式 234 窗，且 150 张 GT 图读的是 `boxed/`（画了框的）副本，分数不可比（§4b）。
5. **Set B 清单里 B01 与 B03 是同一张图**（sha256 相同），实际只有 7 张不同图像；未改清单，仅披露（§6）。
6. **v2 的结论不能当作定位增益**：教师门控未通过（`stopped_gate`），只完成 fold0 验证折；本方案没有把 v2 的重排结果当作框输出。
7. 没有使用 GPU，没有重新编码 Set A 的 embedding（沿用冻结缓存），符合契约。
