# GeoAurora-VL — 统一预测框推理说明（notes）

方案 id：`GeoAurora-VL`　工作目录：`D:\success\GeoAurora-VL`（只读）
推理代码：`D:\success\predict_boxes_all_schemes\code\run_geoa_aurora.py`
几何量抽取脚本：`D:\success\predict_boxes_all_schemes\code\geo_neg_extract.py`（调用方案自己的 `src/geometry/*`）
输出：`preds\GeoAurora-VL_A.csv`（354 图 × 5 行）、`preds\GeoAurora-VL_B.csv`（8 图 × 5 行）

> **能否不训练就算出分数？** 分数本身**不能**完全不训练：本方案唯一的可学习部件是
> 一个 98 维几何特征上的**逻辑回归**（`sklearn`，C=0.5，`class_weight="balanced"`）。除此之外的一切
> ——像素侧的曲率/骨架/拓扑/绕数/可靠性、以及冻结的 Qwen3-VL-Embedding-2B 语义分——都可以在
> **不训练**的情况下由图像像素（CPU，PIL/cv2/skimage）和共享 2048 维 embedding 直接算出。
> 逻辑回归没有随仓库发布权重，因此本交付**按其配方重新拟合**（每次 <1 s），并在 §4 证明该重拟合能**逐位复现**
> 方案自己保存的候选分数（max |Δ| = 0.0）。
> **方案自己的结论是部分否定的**（`reports/Research_Conclusions.md:11-16`）：几何分支显著优于冻结语义分支，
> 但无法与“结构量 + 中心先验”的 5 维平凡基线区分开；语义—几何融合没有增益；边界修正中性偏负。
> 本 notes 如实按此呈现。

---

## 1. 选定的方法配置：`E2 LinearFusion`，variant=`strict`，α = 0.25

| 项目 | 值 | 依据 |
|---|---|---|
| 候选集 | 共享多尺度滑窗表（small 64 / medium 110 / large 176，50% 重叠；每图 230 窗，354 图共 81,352 窗） | 契约 §2；方案 phase4 的 `A_fixed` 是同一协议（每图 234 窗，见 §4.4） |
| 语义分支 | 冻结 Qwen3-VL-Embedding-2B，文本库 `T1_balanced`，聚合 = `prototype`（D_proto = cos(c_pos) − cos(c_neg)） | `src/fusion/semantic_scoring.py:23` `DEFAULT_SEMANTIC = ("T1_balanced","prototype")` |
| 几何分支 | 98 维 AGSE 特征的逻辑回归（`C=0.5`, `StandardScaler`, `class_weight="balanced"`） | `experiments/phase3_fusion.py:128-141` |
| 标签 | `strict`：正 = IoU≥0.5；负 = 非涡旋整图的窗口；其余 ignore | `experiments/phase3_fusion.py:12-17,121` |
| 融合 | `S = α·z(S_sem) + (1−α)·z(S_geo)`，`z = (x−median)/IQR`（图内稳健标准化），α = **0.25** | `src/fusion/linear_fusion.py:11-13`；α 由验证集选出 |
| 后处理 | 图内 NMS(IoU 0.3) → top-5 | `common_io.topk_boxes`；与方案 `proposals/sliding_windows.rank_topk` 算法一致 |

**为什么是 α = 0.25 / variant = strict**：`results/phase3_fusion/fusion_selection_val.csv` 里
`strict|linear|0.25` 的 `val_recall@5_iou0.3 = 0.8667` 是全部 20 个 (variant, kind, α/λ) 组合中的最高值
（`weak|linear|0.0` 与 `weak|linear|0.25` 同为 0.8667，代码用严格 `>` 比较，先遍历到的 `strict|0.25` 胜出，
见 `experiments/phase3_fusion.py:229-250`）。该选择写进了 `reports/Fusion_Experiment_Report.md` §1
（“选中的配置：variant=`strict`，alpha=0.25”）与 `Research_Conclusions.md:26`（E2 线性融合 α=0.25）。

**为什么不用几何候选（E4/E5）**：`Research_Conclusions.md:28-29` 与 `results/phase5_refinement/endtoend_metrics.csv`
显示 E4（几何候选 + 几何打分）R@5@0.3 = 0.567，远差于 E1/E2 的 0.933；方案自己把原因写在
`Research_Conclusions.md:63-65`（候选只有 61 个、边界更紧、打分不稳定）。为**可比性**，本交付一律在共享的
230 窗候选表上算几何分数再融合语义分数（这正是契约 §2 的候选集）。
**为什么不用 E3（可靠性融合）**：验证集把 λ 选到 0.5 但测试更差（R@5@0.3 0.767），
`Research_Conclusions.md:58-59` 明确“可靠性加权显著更差，因为真涡旋的 q_g 反而更低”。

## 2. “checkpoint”与哈希

**本方案没有 `checkpoints\` 目录，也没有任何训练权重文件。** 唯一的学习产物是运行时拟合的逻辑回归
（未持久化，`fit_geometry_scorer` 只 `return model`）。因此下表给出的是**复现所依赖的冻结输入**的哈希：

| 文件 | 用途 | SHA256 |
|---|---|---|
| `results\phase1_geometry\geometry_features_small.csv` | 小尺度 98 维特征（缓存） | `FC901E09CD958684EAF6595440E5D0045EBB0A54DCAAFBD122EA4B3A90470848` |
| `results\phase1_geometry\geometry_features_medium.csv` | 中尺度 98 维特征（缓存） | `75381F5DA8FC648BB9A9D7270EEAFFF39D71794FB4057015AA80D2FABD2EEAC8` |
| `results\phase1_geometry\geometry_features_large.csv` | 大尺度 98 维特征（缓存） | `433AD025416261F8944EC272DCB1DFF7EDC269F565F4A82C902FFA1FADD0D3C7` |
| `results\phase3_fusion\scored_candidates_medium.csv` | 方案保存的逐候选分数（复现目标） | `7FBCFCFC47E7E726F5CCE9658386FD1C662BBFD5ED5CD09350DD5DD90977436E` |
| `aurora_qwen_embedding_study\embeddings\text\text_embeddings.npy` | 156 条文本 embedding（语义原型） | `08DC409E824C83B78042FCFB4142FCEC9826CF5EA79279C901B8B44081941A6A` |

本交付**新生成**的唯一中间产物（因为共享候选表覆盖 354 图，而方案只缓存了 210 图的几何特征）：

| 文件 | 内容 |
|---|---|
| `predict_boxes_all_schemes\cache\geo_A_shard{0..5}of6.csv` | 144 张**无 GT** 负图 × 230 窗 = 33,120 行的 98 维 AGSE 特征（用方案自己的 `extract_crop_geometry`，CPU） |
| `predict_boxes_all_schemes\cache\geo_B_shard{0,1}of2.csv` | Set B 8 图 × 4,410 窗的 AGSE 特征 |
| `code\geo_neg_extract.py --verify 2` | 忠实性自检：重算 2 张**已有缓存**的图（460 窗），与缓存比对，见 §4.5 |

## 3. 打分公式与代码位置

**一句话**：`S = 0.25 · z(S_sem) + 0.75 · z(S_geo)`，`S_sem = cos(E(win), c_pos) − cos(E(win), c_neg)`
（`T1_balanced` 文本库的两个单位质心），`S_geo = decision_function(LogisticRegression(98 维 AGSE))`，
`z` 是**图内** `(x − median)/IQR`；然后 NMS(IoU 0.3) 取前 5。

- 语义：`src/fusion/semantic_scoring.py:27-34`（读 `patch_scores_*.csv` 的 `D_proto_T1_balanced` 列）；
  本交付对 354 图**重新计算** `D_proto`（`run_geoa_aurora.py::sem_scores`，用 156 条文本 embedding 的
  正/负质心），并在 210 张有缓存的图上与方案保存值逐一比对：**max |Δ| = 0.0**。
- 几何：`src/geometry/geometry_extractor.py:73-160`（`extract_crop_geometry`：预处理 P2_bgsuppress →
  Frangi 骨架 → 曲率 `curvature.aggregate_paths` → 绕数 `winding.winding_descriptors` →
  拓扑 `topology.topology_features` → 可靠性 `reliability.geometry_reliability`，working_size = 96）
- 融合与标准化：`src/fusion/linear_fusion.py:11-13`、`experiments/phase3_fusion.py:218-222`
- 65 行推理实现：`predict_boxes_all_schemes\code\run_geoa_aurora.py`（`do_oof` / `do_setb`）

## 4. 数值复现（5 项，全部通过）

复现命令：`run_geoa_aurora.py --do checks`（结果落在 `cache\v1_run_report.json`）。

### 4.1 逐候选分数 vs `scored_candidates_medium.csv`（10,290 窗，方案自己的 train/val/test 划分）

| 列 | 我的重算 vs 方案保存 | 判定 |
|---|---|---|
| `sem_score`（D_proto_T1_balanced） | max \|Δ\| = **0.0** | ✅ 完全一致 |
| `geo_score_strict` | max \|Δ\| = **0.0** | ✅ 完全一致 |
| `geo_score_weak` | max \|Δ\| = **0.0** | ✅ 完全一致 |
| `S_semantic` (= z(S_sem)) | max \|Δ\| = **0.0** | ✅ |
| `S_geometry` (= z(S_geo_strict)) | max \|Δ\| = **0.0** | ✅ |
| `S_linear_best`（α=0.25 融合） | max \|Δ\| = **5.0e-6**（10,290 行中 9,230 行 ≤1e-6） | ✅（CSV 只存 6 位有效数字） |

### 4.2 逐图 top-5 vs `results/phase3_fusion/fusion_predictions.csv`（val+test，91 图）

| 方法 | 行数 | 框最大偏差* | 最大 \|Δscore\| | \|Δscore\|<1e-3 |
|---|---|---|---|---|
| `E0_SemanticOnly` | 455 | **0.0** | 5.0e-6 | 455/455 |
| `E1_GeometryOnly` | 455 | **0.0** | 5.0e-6 | 455/455 |
| `E2_LinearFusion` | 455 | **0.0** | 5.0e-6 | 455/455 |

\* 方案把框坐标四舍五入到 2 位小数、分数到 5 位，故“0.0”表示**四舍五入后完全相同**（即 IoU = 1.0）。

### 4.3 测试集指标 vs `results/phase3_fusion/fusion_ablation.csv`（30 张有框 + 41 张负图）

| 方法 | R@1@0.3 | R@5@0.3 | R@5@0.5 | Pointing@1 | mean IoU@5 |
|---|---|---|---|---|---|
| E0 语义（我 / 方案） | 0.4667 / 0.4667 | 0.6000 / 0.6000 | 0.2000 / 0.2000 | 0.5000 / 0.5000 | 0.3334 / 0.3334 |
| E1 几何（我 / 方案） | 0.6000 / 0.6000 | 0.9333 / 0.9333 | 0.4667 / 0.4667 | 0.5667 / 0.5667 | 0.4805 / 0.4805 |
| E2 融合（我 / 方案） | 0.5667 / 0.5667 | 0.9333 / 0.9333 | 0.4667 / 0.4667 | 0.5667 / 0.5667 | 0.4767 / 0.4767 |

（本表刻意用方案自己的 `evaluation.localization_metrics`，以便与其报告口径一致。）

### 4.4 候选覆盖 vs `results/phase4_proposals/coverage.csv`（phase 4）

用方案自己的 `sliding_windows` 重建 `A_fixed`、用其 `proposals_geometry.csv` 重建 `B_geometry`/`C_hybrid`，
按**同样的随机子采样预算估计**（20 次抽样、同一 seed 20261113、同一 RNG 消耗顺序）重算 450 行：

| 候选集 | 每图候选 | Oracle IoU 最大偏差 | 所有 recall@K@IoU 最大偏差 |
|---|---|---|---|
| A_fixed | 234 | 5.0e-07 | **0.0** |
| B_geometry | 60.9 | 1.0e-04 | **0.0** |
| C_hybrid | 294.9 | 8.5e-05 | **0.0** |

**顺带确认**：共享候选表与方案的 `A_fixed` 是同一协议，但共享缓存每图只有 **230** 窗（= 少 4–5 个小尺度窗，
150 张有框图上共 668 个 A_fixed 窗不在共享缓存里，覆盖 98.3%），所有方案的统一评价都在这 230 窗上进行。

### 4.5 phase 5 边界修正 vs `results/phase5_refinement/refinement_details.csv`

| 项目 | 我算的 | 方案 `refinement_effect.csv` |
|---|---|---|
| 行数 / 涉及图 | 1050 行 / 210 图（其中 test 30 图） | 同 |
| 由存盘框重算的 `iou_gt_before` vs 存盘列 | max \|Δ\| = **5.0e-5**（6 位有效数字舍入） | — |
| mean IoU before → after（test，取每图 5 框最好） | 0.4758 → 0.4823（+0.0065） | 0.4758 → 0.4823（+0.0065） |
| frac improved / degraded | 0.3333 / 0.2000 | 0.3333 / 0.2000 |

**未重跑的**是 refinement 搜索本身（每个框 5 档尺度 × 9 个位移都要重算 AGSE）；本交付**不使用**该步骤，
因为方案自己判定 C3「不成立（中性偏负）」（`Research_Conclusions.md:89`）。

### 4.6 几何特征抽取的忠实性自检（`geo_neg_extract.py --verify 2`）

对 2 张**已有缓存**的图（460 窗）用本交付的抽取循环重算，与 `geometry_features_*.csv` 比对：
109 个数值特征中 **88 个 max|Δ| ≤ 1e-6**，**全部 109 个 ≤ 5e-4**（残差来自 CSV 的 6 位有效数字存储，
最大的是 `img_p95` / `struct_snr` / `img_mean` = 5.0e-4）。因此 144 张负图的新特征与缓存特征同源同参。

## 5. Set A 的 out-of-fold 指标（354 图，150 张有框）

**协议**：共享 `outer_folds.csv` 的 5 折；折 f 的训练集 = 其余 4 折的全部窗口（正 = 与 GT 的 IoU≥0.5，
负 = 204 张非涡旋整图的所有窗口，其余 ignore），几何逻辑回归在折内重拟合，折 f 的图只由折 f 的模型打分
（`fold` 列写的就是 `outer_fold`）。语义分支与折无关。训练样本：143 正 / 46,920 负 / 34,289 ignore。

| 指标（150 张有框图，OOF） | E2 融合 α=0.25（**交付配置**） | E1 仅几何 | E0 仅语义 | 方案报告的 E2（test，30 图） |
|---|---|---|---|---|
| Recall@1 IoU0.3 | **0.5867** | 0.4133 | 0.4200 | 0.5667 |
| Recall@5 IoU0.3 | **0.9333** | 0.9133 | 0.7000 | 0.9333 |
| Recall@5 IoU0.5 | **0.3733** | 0.3133 | 0.3067 | 0.4667 |
| Pointing@1 | **0.8933** | 0.7533 | 0.6533 | 0.5667 |
| mean best IoU@5 | **0.4676** | 0.4537 | 0.3778 | 0.4767 |

逐折 Recall@5@0.3 / mean IoU@5：折0 0.9737/0.4536、折1 0.9211/0.4690、折2 0.9032/0.4734、
折3 0.9412/0.4597、折4 0.9231/0.4844（每折 17–38 张有框图）。

**与方案数字的关系**：R@5@0.3 与方案 test 值**完全一致**（0.9333），mean IoU 接近（0.4676 vs 0.4767），
R@5@0.5 偏低（0.3733 vs 0.4667）。三点不同：① 评价图数 150 vs 30；② 折的划分不同（方案是事件级 60/20/20，
本交付用共享 `outer_fold`）；③ 本交付的负样本来自 204 张非涡旋图，方案只用了其中 60 张。
`Pointing@1` 数值差异大是因为**口径不同**（方案 = 第 1 名框中心落在 GT 内；`common_io` = top-k 中任一框 IoU≥0.1）；
§4.3 用方案自己的函数复现时两者完全一致。

## 6. Set B（8 张新图，4,410 窗）

- 候选窗：共享 `data\setB_windows_index.csv` + `data\setB_emb.npy`（`code\encode_setB.py`，同一官方
  Qwen3-VL-Embedding-2B、64/110/176 + 50% 重叠）。
- 几何量：**从像素现算**（`geo_neg_extract.py --set B`，2 个进程，共 241 s，4,410 窗 × 98 维，CPU）。
- 协议：契约 §3 的“5 个 fold 模型平均” → 5 个 outer-fold 逻辑回归 `decision_function` 的算术平均，
  再做图内 z 标准化与 α=0.25 融合；语义分与折无关。
- 写 `fold = -1`、`seed = 0`；8 图 × 5 行 = 40 行，全部框在图像边界内。

## 7. 偏离、风险、未完成项（如实列出）

1. **没有权重文件 ⇒ 逻辑回归按配方重拟合**。重拟合已被 §4.1 证明与方案保存值逐位一致（Δ=0.0），
   因此这不是“另一个模型”，而是同一模型的可复现重建。
2. **5 折不是方案自己的划分**：方案用事件级 60/20/20 的单次划分（`data/splits/data_split.csv`），
   没有 5 折权重。为满足契约 §3 的 out-of-fold 要求，本交付在共享 `outer_fold` 上重拟合 5 次。
   §4 的复现数字全部来自**方案自己的划分**，§5 的交付数字来自 `outer_fold`，两者不可混用。
3. **重要发现（诚实披露）**：方案的 `geometry_columns()`（`experiments/phase3_fusion.py:71-92`）只排除
   **不带后缀**的 `xmin/ymin/xmax/ymax`；而 `build_candidates` 里 `merge(..., suffixes=("","_g"))` 把几何表的
   坐标变成 `xmin_g/ymin_g/xmax_g/ymax_g` 并**保留进了 98 维特征矩阵**（我在 `--do checks` 里复现到同一列序：
   前 4 列正是 `xmin_g…ymax_g`，总数 98 = 94 个 AGSE 特征 + 4 个绝对坐标）。也就是说“几何分支”其实可以使用
   窗口的绝对位置（中心先验）。这与方案自己的混淆控制结论一致（`Research_Conclusions.md:39`：5 维
   “中心 + 结构量” R@5@0.3 = 0.933 / mean IoU 0.517，与 98 维几何的 0.933 / 0.480 无法区分）。
   本交付**按方案原样**保留这 4 列（否则就不是复现），但读者必须知道这一点。
4. **144 张负图的几何特征是本次新算的**（方案只缓存了 210 图 = 150 GT + 60 负）。这些图全部 `has_gt = 0`，
   不影响任何指标，只影响它们自己的 top-5 框；忠实性见 §4.6。
5. **未使用几何候选（E4/E5）与边界修正（E6）**：方案自己判定它们更差（R@5@0.3 0.567）或中性偏负（+0.0065 IoU）。
   若上层要复现那两条线，需要重跑 `phase4/phase5` 的候选生成（~63 s/210 图）与 refinement（每框 45 次 AGSE）。
6. **未做**：图像级拒检（FPR），因为契约只要框；`Gate 1/Gate 2` 的统计检验也只做了引用，未重算。
7. **candidate 表差异**：共享表 230 窗/图 vs 方案 `A_fixed` 234 窗/图（§4.4，缺 668 个窗 / 150 图 = 0.98% 的
   A_fixed 窗）。若上层要求 234 窗协议，需要先把那 4–5 个被丢弃的小窗补回缓存并重编码。

## 8. 复现命令

```powershell
$py='D:\success\.venv\Scripts\python.exe'; $env:PYTHONUTF8='1'
# 1) 补齐 144 张负图 + Set B 的几何特征（各 6 / 2 个独立进程；沙箱禁止 multiprocessing 管道）
python code\geo_neg_extract.py --set A --shard 0 --nshards 6     # 400 s/分片
python code\geo_neg_extract.py --set B --shard 0 --nshards 2     # 121 s/分片
# 2) 复现 + Set A OOF + Set B + 写 preds
Start-Process -FilePath $py -ArgumentList 'D:\success\predict_boxes_all_schemes\code\run_geoa_aurora.py','--do','all' `
  -RedirectStandardOutput D:\success\tmp\_v1all.out -RedirectStandardError D:\success\tmp\_v1all.err -NoNewWindow -Wait
```

**确定性已验证**：完整重跑一遍 `--do all` 后，两个 preds CSV 的 SHA256 与首次运行完全相同
（`GeoAurora-VL_A.csv` = `86DC15C3…E038`，`GeoAurora-VL_B.csv` = `5150CE58…5D13`）。
