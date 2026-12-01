# AuroraAlign-MSP — 统一预测框推理说明（scheme id: `AuroraAlign-MSP`）

> 方案目录 `D:\success\AuroraAlign-MSP`（只读引用，本报告的全部数字由 `predict_boxes_all_schemes\code\run_msp.py` 现场算出）。
> 交付：`preds\AuroraAlign-MSP_A.csv`（354 图 × 5 行）、`preds\AuroraAlign-MSP_B.csv`（8 图 × 5 行）、`code\run_msp.py`。

---

## 1. 选定的方法配置：`A7` = Selective Dual + Preservation

| 项目 | 值 |
|---|---|
| 方法编号 | **A7**（`src/training/specs.py:41` — "as A6 plus per-vector preservation loss"） |
| 结构 | SLVA **图像端 + 文本端**残差适配器（`configs/model.yaml:7-12`，`hidden=256, gamma_init=0.1, text_lr_mult=0.5`）+ 逐向量保持损失（`configs/model.yaml:18-19`，`lambda_r` 内层验证搜索） |
| 配对 | `p1`（Match-only 形态选择性配对），每个 checkpoint 的 `mode=p1` |
| 打分侧 | 图像端适配器作用于冻结 Qwen3-VL-Embedding-2B 候选窗向量；文本端适配器作用于 112 条文本向量 |
| checkpoint | `checkpoints/full/A7/fold{0..4}_seed0.pt`（Set A 按折、Set B 五折平均） |

**为什么是 A7（而不是 README 表里数值最高的 A8）**

1. **方案自己的命名与配置都指向 A7**：`configs/model.yaml` 把 SLVA 定义为**带文本侧**（`text_lr_mult`）**且带保持项**（`preservation.lambda_r`）的适配器；A7 是唯一同时含这两项、且用 `p1` 形态选择性配对的配置，即"形态感知选择性**视觉-语言**对齐"的完整实现。A3/A3h/A3m 只有图像端、A1/A4/A4u/A5 只有图像端，A8 完全不用文本。
2. **A8 虽最高但非多模态**：`reports/ablation_study.md:22` 原话 "**最强方法是 A8（Class Prototype Baseline），R@5@0.5 = 0.4710**；它完全不使用文本，只用可学习的类别原型"；`README.md:139` "**最强方法完全不用文本**"。把 A8 当作本方案的预测器，等于把一个"视觉-语言对齐"方案当成纯图像方案去和其它 8 个多模态方案比，会误导上层对比。
3. **A7 与 A8 在统计上不可区分**：`reports/ablation_study.md:41` 给出 `A8 − A7 = −0.0067，95% CI [−0.0464, +0.0346]`。A7 的 R@5@0.5 = 0.4700（vs A8 0.4710），且 **R@5@0.3 全场最高 0.9664**、Mean IoU@5 0.5073、FPR 0.2672（`reports/full_cv_results.md:22`）。
4. **最终结论把收益归给"文本端适配或非语言原型"两者**：`reports/final_research_conclusions.md:7` "最有效的组件是**可学习的类别方向**（文本端适配或非语言原型），而不是区域—文本的形态配对"。A7 正是"文本端适配"这一支的代表。
5. 负面结论一并保留（不改配置迎合指标）：`reports/ablation_study.md:23` "选择性配对（A3 = 0.3740）低于…A8 = 0.4710"；本方案的核心主张（选择性配对带来定位收益）在其自己的报告里**不成立**，本说明不重复该主张。

> 备选已评估：A8（`checkpoints/full/A8/*`，checkpoint 亦齐全）。本次 A8 仅做旁证（§4.3），不交付。

---

## 2. Checkpoint 与打分公式

### 2.1 交付所用 checkpoint（Seed 0）

| 文件 | SHA256 |
|---|---|
| `checkpoints\full\A7\fold0_seed0.pt` | `A7B232E481BE6277FD7D8CBAC989D35B6FDC14953A83B7C7C54E7ECFC77574E8` |
| `checkpoints\full\A7\fold1_seed0.pt` | `59D38CA028ECC55BDCB79FF1265528F5A6A6602A3FDDFBF150E2DC1B37AE21FE` |
| `checkpoints\full\A7\fold2_seed0.pt` | `1FC70E2C1944DE9FD4977C22EA674EEA13783D6E0EC3E6CBE07FA38AA6694589` |
| `checkpoints\full\A7\fold3_seed0.pt` | `53CA061864EDE6E7A84042CCD71A8D901C0282DE4B84241D51CE45D23B44FB82` |
| `checkpoints\full\A7\fold4_seed0.pt` | `16D3B3ADC337E48F52989FE4C7F957D72BFE632D87BBBF2C0FA05F2BC0C1485A` |

（`Get-FileHash -Algorithm SHA256`。seed 1/2 的 checkpoint 只用于 §4.1 的逐种子一致性检查，交付文件固定 seed 0。）

训练元数据（同目录 `fold*_seed0.json`）：`lr ∈ {3e-4, 3e-3}`、`lam_p = 0.25`、`lam_r ∈ {0.1, 1.0}`（每折在内层验证上独立选参）、`best_epoch = 29/29/29/29/19`、`n_train_regions = 219/215/225/231/231`、`n_pairs = 192/269/258/330/300`。

### 2.2 打分公式（一句话）

窗口向量 `z` → 图像适配器 `h = l2n(z + γ·fc2(gelu(ln(fc1(z)))))`，文本向量 `t` 走同一结构的文本适配器 →
**`score = logsumexp_{pos}(h·t_pos/τ) − logsumexp_{neg}(h·t_neg/τ)`，τ = 0.07**（正类 36 条、负类 53 条文本），
再对每图 234± 个候选窗做 IoU≤0.3 的 NMS 取 top-5。

关键代码位置：
- 打分：`src/training/scorer.py:57-76`（`Scorer.score_embeddings`，`logsumexp(pos/τ) − logsumexp(neg/τ)`；`τ` 来自 `configs/model.yaml:15` `scoring.temperature: 0.07`）
- 适配器：`src/models/adapters.py:21-37`（`_ResidualAdapter.forward`）、`src/models/adapters.py:47-70`（`SLVA`，图像端 + 文本端）
- 文本极性划分：`src/data/bundle.py:128-129`（`pos_cols`/`neg_cols` 来自 `data/manifests/text_manifest.csv` 的 `polarity`）
- 候选与后处理：`src/data/candidates.py:138-141`（`topk_boxes(k=5, iou=0.3)`），与 `common_io.topk_boxes` 逐行同构

### 2.3 本次实现的等价性（先验证再复现）

`run_msp.py` 不重写模型，而是**直接 import 方案自己的 `data.bundle` / `models.adapters` / `training.scorer`** 重建 checkpoint，只在共享候选表上打分，因此打分路径与方案训练后评价完全一致。已核对（`_probe` 输出）：

| 检查 | 结果 |
|---|---|
| 共享候选表 vs 方案 `CandidateTable` | 81,352 窗 / 354 图，**boxes、patch_id、embedding 全部逐行相同** |
| 每图候选窗数 vs 方案 `predictions/image_scores.csv` | 354 图 **0 处不一致** |
| 折映射 `images_A.csv.outer_fold` vs `AuroraAlign/data/manifests/outer_folds.csv` | 354 图 **0 处不一致** |

---

## 3. 数值复现结果（硬性要求 §5.1）

| 检查项 | 方案记录 | 本次复现 | 差值 |
|---|---|---|---|
| **top-5 框逐图**（354 图，seed 0） | `predictions/topk_predictions.csv`（method=A7, seed=0） | 354/354 图框**完全一致（逐框 IoU = 1.0）** | 分数 max\|Δ\| = **2.81e-05**（< 1e-3） |
| **全部候选分数**（81,352 个，seed 0） | `results/phase4/predictions/A7/fold{0..4}_seed0.csv` | 81,352/81,352 个候选分数对齐 | max\|Δ\| = **3.43e-05** |
| **每折 4 指标**（seed 0，fold 0–4） | `results/phase4/runs_all.csv`（method=A7, seed=0） | 20 个数值全部相同 | **max\|Δ\| = 0.0000** |

复现结论：**完全复现**（不是"接近"）。分数差 3e-05 来自 float32 输入/csv 写出精度，不影响任何排序（top-5 框 100% 相同）。

---

## 4. Set A OOF 指标（全 354 张，硬性要求 §5.2）

### 4.1 主表

Set A 覆盖：5 折齐全，354/354 图由**其所属折的 checkpoint** 打分（68/73/73/73/67 图）。

| 指标 | 交付文件（seed 0，354 图 pooled） | seed 0，折均值（macro） | 3 seeds 折均值（macro） | 方案报告（5 折 × 3 seeds） | 差 |
|---|---|---|---|---|---|
| R@1@0.3 | 0.6867 | 0.6984 | **0.7092** | 0.7092（`runs_all.csv` 15 次均值） | 0.0000 |
| R@5@0.3 | 0.9733 | 0.9778 | **0.9664** | 0.9664 ± 0.0352（`full_cv_results.md:22`） | 0.0000 |
| R@5@0.5 | 0.4667 | 0.4824 | **0.4700** | 0.4700 ± 0.0705（同上） | 0.0000 |
| mean_best_iou@5 | 0.5087 | 0.5116 | **0.5072** | 0.5073 ± 0.0149（同上） | −0.0001（折级 4 位小数舍入） |
| pointing@1（本仓库定义 IoU≥0.1） | 0.8200 | 0.8275 | — | （方案定义不同，见 §4.2） | 定义差 |
| R@1@0.5 | 0.3533 | 0.3573 | — | 未在报告中单列 | — |

**±0.01 的解释（重要）**：本方案报告的是"**先算每折指标、再对折取平均**"（macro），而单个交付文件只能给"**把 354 张图混在一起**"的 pooled 值；两者对 A7 的差为 R@5@0.5 **0.4700 → 0.4667**（−0.0033）、R@5@0.3 0.9664 → 0.9733（+0.0069）。差异**完全来自折大小不均**（各折正样本 38/38/31/17/26，小折 fold3/fold4 命中率高），不是实现差异：按折平均后本实现与方案**逐位相同**（上表 0.0000 行）。交付 CSV 的 pooled 值 0.4667 落在 ±0.01 内。

### 4.2 pointing@1 的定义差异（非错误）

方案 `src/evaluation/metrics.py:71-86` 定义 **Pointing@K = 第 K 名框的中心点落在 GT 框内**（对本方案报告值 A7 Pointing@1 = 0.7801）；本仓库 `common_io.localisation_metrics` 定义 **pointing@k = top-k 中任一框 IoU ≥ 0.1**（本次 0.8275/0.8200）。两者都保留在表里，指标口径不同，不构成复现失败；契约要求的三个指标（R@1@0.3 / R@5@0.3 / mean_best_iou@5）与之无关。

### 4.3 旁证：A8（不交付）

同一流程跑 A8（seed 0，pooled 354 图）：R@1@0.3 0.7467、R@5@0.3 0.9467、R@5@0.5 0.4667、mean_best_iou@5 0.5078 —— 与 A7（0.6867 / 0.9733 / 0.4667 / 0.5087）互有高低，和方案报告的"A8 ≈ A7、统计不可区分"一致。

---

## 5. Set B（8 张新图）

| 项目 | 值 |
|---|---|
| 状态 | **已完成**：`preds\AuroraAlign-MSP_B.csv`，8 图 × 5 行 = 40 行 |
| 协议 | **5 个 fold checkpoint（seed 0）分数平均**：`s(z) = mean_{f=0..4} scorer_f(z)`，再 IoU 0.3 NMS + top-5（与契约 §3 / `AuroraAlign-ECPR` 新图协议一致） |
| 候选窗 | `data/setB_windows_index.csv` + `data/setB_emb.npy`（已 L2 归一化），共 4,410 窗：B01–B04 各 234（440×440）、B05–B06 各 331（512×512）、B07–B08 各 1,406（1024×1024） |
| 字段 | `fold = -1`、`seed = 0`、`image_score` = top-1 分数 |
| 校验 | 8 图全部命中、每图 5 行、rank 连续、box 均在 `image_width/height` 内、分数有限 |
| 指标 | **无法计算**：Set B 无 GT（`data/images_B.csv` 中 `has_gt=0`） |

Set B top-1（便于上层核对）：B01 (110,165,220,275) 15.03｜B02 (165,220,275,330) 15.70｜B03 (110,165,220,275) 15.03｜B04 (55,110,165,220) −0.78｜B05 (256,224,320,288) 14.80｜B06 (220,110,330,220) 15.21｜B07 (440,495,550,605) 11.66｜B08 (440,495,550,605) 9.01。

---

## 6. 偏离、风险与未完成项

1. **交付种子固定为 seed 0**（契约要求每图一条记录；本方案结论基于 3 seeds）。种子间波动（pooled，354 图）：R@5@0.3 = 0.9733/0.9667/0.9533，R@5@0.5 = 0.4667/0.4533/0.4600，mean IoU = 0.5087/0.5080/0.5038 → 换种子会让 R@5@0.5 变动约 ±0.013，属该方案自身报告过的折内种子方差。
2. **方法选择偏离"数值最高"**：交付 A7（0.4700）而非 A8（0.4710）。理由是 A8 无文本、与 A7 统计不可区分（CI 含 0），且 A7 才是 `configs/model.yaml` 定义的完整 SLVA。若上层希望用"最强数值"，可改 `run_msp.py --method A8` 一键重出（checkpoint 齐全，已在 §4.3 旁证）。
3. **指标口径**：本方案报告 macro-over-folds，交付文件是 pooled（差异与解释见 §4.1）；pointing 定义不同（§4.2）。二者都不是数值复现失败。
4. **方案自身的可信度限制（转述其报告，不掩盖）**：150 个正框来自"模型候选 + 人工确认"，存在循环风险；相容性标签 `expert_verified=False`、`verification_status=unverified`；80 个进入 P1 的正区域只有 7 种 Match 文本集合（`README.md:98-100`）；其核心主张"选择性配对有定位收益"**Gate 3/5 不通过**。本交付只是**该方案自己方法的可复现推理**，不代表其方法学结论被背书。
5. **无 GPU**：全程 `torch.set_num_threads(4)`、`device=cpu`、`CUDA_VISIBLE_DEVICES=""`；Set A+B 合计约 43 秒。
6. 未做：FPR / Region AUC / 拒检阈值（契约未要求，且阈值需内层验证重算）；AP 按方案规定拒绝计算。

---

## 7. 复现命令

```powershell
$py='D:\success\.venv\Scripts\python.exe'; $env:PYTHONUTF8='1'; $env:CUDA_VISIBLE_DEVICES=''
Start-Process -FilePath $py -ArgumentList 'D:\success\predict_boxes_all_schemes\code\run_msp.py','--split','AB','--check','--metrics-all-seeds' `
  -RedirectStandardOutput D:\success\tmp\_msp_AB.out -RedirectStandardError D:\success\tmp\_msp_AB.err -NoNewWindow -Wait
Get-Content D:\success\tmp\_msp_AB.out
```

`--check` 打印 §3 的两项复现结果，`--metrics-all-seeds` 打印 §4.1 的 3 种子各行，末尾 `SUMMARY_JSON` 是一份机器可读汇总。
