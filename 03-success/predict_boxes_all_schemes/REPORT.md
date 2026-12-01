# 9 个实验方案 · 统一预测框推理报告

目录：`D:\success\predict_boxes_all_schemes`
日期：2026-11-15
运行设备：RTX 2060 6 GB（仅用于新增图片的 2B 编码；9 个方案的打分全部 CPU）

---

## 0. 一句话结论

9 个方案全部**在真实权重上、对同一批图片、跑出了自己的预测框**，每张图 5 个框 + 分数，
并且每个方案都用它自己保存的逐图预测做了**数值回归**（大多数是逐框/逐分数完全一致）。
9 套框的可视化、两份指标表、两两一致性矩阵、可浏览的 HTML 画廊都已生成。

但结果本身给出一个不客气的结论：**这些方案在“框”上高度冗余，真正拉开差距的是“用不用语言文本”，而不是方法名字。**
`AuroraAlign-ECPR` 与 `AuroraAlign-HVRG` 的 top-1 框 **91.0% 完全相同**；
`MSP↔ECPR 70.9%`、`MSP↔HVRG 68.9%` 相同。原因见 §5（有实锤）。

---

## 1. 两批图片

| 集合 | 内容 | 数量 | GT 框 | 协议 |
|---|---|---:|---:|---|
| **Set A** | `data\真实图片与人工框_150张_20261111`（150 张人工框）+ `data\0`（204 张非涡旋整图） | **354** | 150 | **严格 out-of-fold**：`outer_fold=f` 的图只由 fold f 的 checkpoint 打分 |
| **Set B** | `data` 里**从未编码过**的新图：`data\1`、`data\11`、`Aurora-tscam调整后\{train/1,val/0}`、`Yellow River Station…\Dataset1\{radial,arc}`、`Event\20180324` | **8**（7 个不同像素） | 无 | 5 折 checkpoint **分数平均**（同 `ECPR/experiments/infer_all_images.py`） |

- Set B 的 `B01`（`data\1\001.jpg`）与 `B03`（`tscam\train\1\c_N20031219G033143.jpg`）是 **byte-identical**（sha256 `BE2A35C6…`），
  而且与 Set A 的 `original100_target_T0001` 也是同一张图（`annotated_images.csv` 的 sha256 相同）。因此 Set B 实际是 **6 张全新图 + 2 张重复**。
- 候选窗统一为项目共用协议：small 64 / medium 110 / large 176 px，50% 重叠，**约 230 框/440×440 图**（354 图共 81,352 框）。
- Set A 直接复用 `aurora_qwen_embedding_study\embeddings\patches\*` + `AuroraAlign\data\cached_embeddings\neg_windows_*`
  的冻结 Qwen3-VL-Embedding-2B 向量；Set B 由 `code\encode_setB.py` 现场编码（4,410 窗 / 266 s，官方 `Qwen3VLEmbedder`）。

---

## 2. 每个方案用了哪个配置（以及为什么）

| 方案 | 交付配置 | 依据（方案自己的最终报告） |
|---|---|---|
| AuroraAlign | **phase8 / A6**（dual adapter, T0 码, hard_neg, preserve 0.1, consistency 0.5） | `Research_Conclusions.md` §1 直接把 “AuroraAlign (A6)” 列为完整方法 |
| AuroraAlign-CDG | **R2 / T4 / raw**（候选相关视觉差分 + 非语言原型方向） | `results/phase2/summary.json` 的 `best_local`；`frozen_differential_diagnostic.md` L32 |
| AuroraAlign-CSDM | **D2 “Fixed Common Subspace + Spectral”**（CSDM 本体） | `README.md` §5、`localization_results.md` §1；方案最终结论本就是负结果 |
| AuroraAlign-MSP | **A7 = Selective Dual + Preservation** | `configs/model.yaml` 定义的方法本体；`ablation_study.md`（A8 数值略高但不用文本） |
| AuroraAlign-ECPR | **D8**（= CDG baseline E3 的五折权重） | 该方案不存在第二个框模型；v2 是图排序/门控，不产框（门控未过） |
| AuroraAlign-HVRG | **H7**（setting B, seed0, 逐折内层验证 λ：仅 fold1=0.5，其余 0） | `README.md` L11–12；`results/phase8/*` |
| AuroraAlign-SP | **B3_dual 的替代权重**：base `AuroraAlign phase2/P2_dual` | SP **从未保存任何训练权重**；B3_dual（λ=0）与 base P2_dual 同配方 |
| GeoAurora-VL | **E2 LinearFusion**, variant=strict, α=0.25 | `fusion_selection_val.csv`（验证集最优）、`Research_Conclusions.md:26` |
| GeoAurora-VL-v2 | **E3_dual_hard**, seed=1 | `V2_Comparison.md:15/34`（E3 增益最大、seed1 即其 `test_predictions.csv` 所用） |

---

## 3. Set A（354 图 / 150 有 GT，out-of-fold）指标

| 方案 | R@1 IoU0.3 | R@5 IoU0.3 | R@5 IoU0.5 | Pointing@1 | meanBestIoU@5 | 图级 AUC |
|---|---:|---:|---:|---:|---:|---:|
| AuroraAlign (A6) | 0.5867 | 0.9333 | 0.3933 | 0.9200 | 0.4752 | 0.7011 |
| AuroraAlign-CDG (R2/T4) | 0.6333 | 0.8800 | 0.3867 | 0.8933 | 0.4553 | 0.7727 |
| AuroraAlign-CSDM (D2) | 0.3600 | **0.6733** | 0.2533 | 0.6400 | 0.3689 | 0.5975 |
| AuroraAlign-MSP (A7) | 0.6867 | **0.9733** | 0.4667 | 0.8200 | 0.5087 | 0.6323 |
| AuroraAlign-ECPR (D8) | 0.7200 | 0.9533 | 0.4600 | 0.8400 | 0.5081 | 0.6983 |
| AuroraAlign-HVRG (H7) | **0.7333** | 0.9467 | 0.4267 | 0.8667 | 0.5016 | 0.7550 |
| AuroraAlign-SP (P2_dual) | 0.6733 | 0.9400 | 0.4333 | **0.9400** | 0.4898 | 0.5643 |
| GeoAurora-VL (E2) | 0.5867 | 0.9333 | 0.3733 | 0.8933 | 0.4676 | 0.7009 |
| GeoAurora-VL-v2 (E3/s1) | 0.6267 | 0.9333 | 0.3200 | 0.9133 | 0.4651 | 0.5443 |

> 这张表是**交付口径**（每图一条：单次投票池化，150 张 GT 图上直接算）。各方案自己的报告多用
> “先算每折再对折平均”，两者会有 ±0.01 级差别（折大小不均 38/38/31/17/26），**不是复现失败**；
> 每个方案 notes 里都给了两种口径的对照。

### 3b. 只看“分数最高的那一个框”（top-1）

| 方案 | 最高分框 IoU≥0.3 | IoU≥0.5 | 平均 IoU | 中位 IoU | 正图 top-1 分数 | 负图 top-1 分数 |
|---|---:|---:|---:|---:|---:|---:|
| AuroraAlign | 0.5867 | 0.1600 | 0.3432 | 0.3390 | 0.16 | 0.13 |
| AuroraAlign-CDG | 0.6333 | 0.2267 | 0.3520 | 0.3496 | 0.46 | 0.38 |
| AuroraAlign-CSDM | 0.3600 | 0.1000 | 0.2216 | 0.2055 | 0.33 | 0.25 |
| AuroraAlign-MSP | 0.6867 | **0.3533** | 0.3883 | 0.3990 | 14.35 | 11.20 |
| AuroraAlign-ECPR | 0.7200 | **0.3533** | 0.3978 | 0.4078 | 1.92 | 1.09 |
| AuroraAlign-HVRG | **0.7333** | **0.3533** | **0.4066** | 0.3954 | 6.22 | 4.56 |
| AuroraAlign-SP | 0.6733 | 0.2467 | 0.3821 | 0.3484 | 0.16 | 0.14 |
| GeoAurora-VL | 0.5867 | 0.1933 | 0.3404 | 0.3402 | 1.28 | 1.12 |
| GeoAurora-VL-v2 | 0.6267 | 0.1267 | 0.3393 | 0.3373 | 0.66 | 0.60 |

（`results\top1_stats.csv` / `.md`，由 `code\top1_stats.py` 生成。注意“正图/负图 top-1 分数”的差就是
该方案**拒检能力**的直观量：MSP 14.35 vs 11.20、ECPR 1.92 vs 1.09、HVRG 6.22 vs 4.56 都重叠严重，
说明单看最高分阈值很难把非涡旋图筛掉。）

对应的纯 top-1 可视化在 **`viz_top1\`**：每张图只画该方案 rank-1 的那一个框（红）+ 绿虚线 GT，
包括 `viz_top1\sheets\top1_matrix.jpg`（图片 × 方案 一览矩阵）和 `viz_top1\index.html`。


---

## 4. 数值复现强度（这是本次交付最关键的质量指标）

| 方案 | 回归对象 | 结果 |
|---|---|---|
| AuroraAlign | 自存 15 个 `phase8/A6_f*_s*.csv` | **1062/1062 张图 top-5 框完全一致**，max\|Δscore\|=4.8e-7 |
| AuroraAlign-CDG | `phase2/frozen_differential_all_candidates.csv`（81,352 行） | 打分复现 + **354/354 逐框一致**（数据量级 float32 舍入内）；逐折指标 Δ=0 |
| AuroraAlign-CSDM | `phase4/predictions/D2` + `predictions/topk_predictions.csv` | **354/354 逐框一致**，15/15 run 指标 Δ=0 |
| AuroraAlign-MSP | `predictions/topk_predictions.csv` | **354/354 逐框 IoU=1.0**，81,352 候选 max\|Δ\|=3.4e-5 |
| AuroraAlign-ECPR | CDG `phase0b/predictions/E3/*` | **81,352/81,352** 候选 \|Δ\|<1e-3，354/354 框一致；五折指标逐位相同 |
| AuroraAlign-HVRG | 自存 `d8_scores/*.npz`（H0/D8 部分） | **354/354 一致**，五折 macro Δ≤1e-6；H7 的 73 张 fold1 图**直接取自方案自存预测**（本地缺修正协议 caption embedding） |
| AuroraAlign-SP | base `P2_dual` 10 个 checkpoint | **708/708 张图一致**，R@5@0.3 0.9263 vs 报告 0.9266 |
| GeoAurora-VL | `scored_candidates_medium.csv`、`fusion_predictions.csv`、`phase4/coverage.csv`、`phase5/refinement_details.csv` | 分数列 max\|Δ\|=**0.0**；coverage recall 偏差 0；IoU ≤5e-5 |
| GeoAurora-VL-v2 | `phase8_compare/test_predictions.csv` | 框 max\|Δ\|=**0.0**，分数 4.8e-7；指标逐位相同 |

结构审计（`code\verify.py`）：9/9 通过 —— 覆盖全部 354+8 张图、每图恰 5 行、`fold` 列与 `outer_folds.csv` 完全一致（**无折泄漏**）、
框全部在图像范围内、分数随 rank 单调下降。

---

## 5. 框的可视化在哪、怎么看

```
viz\<方案>\<image_id>.jpg        ← 单图：原图 + top-5 彩框（#1 红 / #2 橙 / #3 黄 / #4 品红 / #5 蓝）+ 绿色虚线 GT
viz_top1\<方案>\<image_id>.jpg   ← 同上，但只画分数最高的 1 个框（推荐先看这个）
viz_top1\sheets\top1_matrix.jpg  ← 【总览图】4 张图 × 9 方案，每格只有 1 个框
viz_top1\sheets\<方案>_contact.jpg ← 该方案 24 张示例，只有 top-1
viz\sheets\<方案>_contact.jpg    ← 该方案 24 张示例（12 正 12 负）缩略图，画 top-2
viz\sheets\compare_<image_id>.jpg← 9 方案并排（top-1 框 + 分数），第一格只有 GT
viz_top1\sheets\setB_<image_id>.jpg ← Set B 新图 × 9 方案并排（top-1）
viz\index.html / viz_top1\index.html ← 浏览器里直接翻看（相对路径，双击即可）
```

总计 **3,283 张**渲染图。控件：`code\render_all.py`。

---

## 6. 实锤：这些方案彼此有多“像”

top-1 框相同的图片比例（Set A，354 图）：

| 方案对 | 同一 top-1 框 | top-1 平均 IoU |
|---|---:|---:|
| **AuroraAlign-ECPR ↔ AuroraAlign-HVRG** | **0.910** | 0.921 |
| AuroraAlign-MSP ↔ AuroraAlign-ECPR | 0.709 | 0.748 |
| AuroraAlign-MSP ↔ AuroraAlign-HVRG | 0.689 | 0.730 |
| AuroraAlign-SP ↔ GeoAurora-VL-v2 | 0.534 | 0.627 |
| AuroraAlign ↔ GeoAurora-VL-v2 | 0.421 | 0.528 |
| AuroraAlign ↔ AuroraAlign-SP | 0.415 | 0.532 |
| AuroraAlign-CSDM ↔ 其他所有方案 | 0.03–0.17 | 0.14–0.28 |

完整 9×9 矩阵：`results\top1_identical_fraction.csv`、`results\top1_mean_iou.csv`、`results\agreement.md`。

**为什么会这样（都有代码/权重级证据）**：

1. **ECPR 的 D8 权重与 CDG baseline E3 的五折 .pt 的 sha256 逐一相同**（我本地核过 5/5）。
   ECPR 没有自己的框回归器，v2 的图排序门控也没过（fold0 val：D8 14/28 vs BT+D8 12/28）。
2. **HVRG 的 H7 在 4/5 折 λ=0**（只有 fold1 用了 0.5），所以 281/354 张图的框**就是** D8 框；它的目标检测增益本来就没跑出来。
3. **SP 从未保存权重**，它的 B3_dual（λ=0）与 base 的 P2_dual 同配方，所以它≈base。
4. **GeoAurora-VL 的“几何”特征里实际含绝对坐标**：`phase3_fusion.geometry_columns()` 只排除了无后缀的
   `xmin/ymin/xmax/ymax`，`merge` 之后的 `xmin_g…ymax_g` 仍留在 98 维里 → 几何分支可以吃“中心先验”，
   这正好解释它自己写的“与 5 维平凡基线无法区分”。
5. **CSDM 是唯一一个明显不同的**（D2 本体，纯子空间+谱，定位弱但独立），这也符合它自报的“解耦无收益”。
6. **CDG 的“候选相关局部环”实际是跨图的**：`ring_indices` 在被评测 split 的拼接 box 数组上算距离，实测
   Set A fold0 的 93,822 个参考里 **98.5% 来自其它图像**（Set B 70.6%）。按原样保留以保可复现；
   把环限制在同图内的消融反而更低（0.6133/0.9200/0.4200），因此其“差分无收益”的否定结论是稳健的。
   另外该参考选择对候选池拼接顺序敏感（换顺序 top-5 只有 5/354 一致），复跑不要改 `load_candidates()` 的顺序。

---

## 7. 交付物清单

| 路径 | 内容 |
|---|---|
| `preds\<方案>_{A,B}.csv` | 18 个文件，每图 top-5 框 + 分数 + 打分折号（`scheme,split,image_id,rank,x0,y0,x1,y1,score,image_score,fold,seed`） |
| `results\summary.csv` / `summary.md` | §3 指标表 |
| `results\agreement.md` + `top1_*.csv` | §6 一致性矩阵 |
| `results\audit.txt` | 结构审计结果 |
| `reports\<方案>_notes.md` | 9 份逐方案说明（配置依据、checkpoint sha256、打分公式、复现对照、caveat） |
| `code\*.py` | 1 个共享 IO 模块 + 9 个 `run_*.py` + 编码/渲染/汇总/审计/一致性脚本 |
| `viz\...` | 3,283 张可视化 + `index.html` 画廊 |

复现方式（全部 CPU，无需 GPU）：

```powershell
$py='D:\success\.venv\Scripts\python.exe'
Start-Process $py 'D:\success\predict_boxes_all_schemes\code\run_msp.py' -RedirectStandardOutput out.txt -RedirectStandardError err.txt -NoNewWindow -Wait
# 然后 render_all.py / summarize.py / agreement.py / verify.py
```

---

## 8. 必须知道的限制（不要过度解读这些框）

1. **Set A 的 354 张图是各方案的训练/验证域**，虽然这里是严格 out-of-fold，但它们仍属“域内”，
   不能代表对 `data` 里那 15,763 张图的泛化。
2. **Set B 只有 7 张不同图**，且 2 张与 Set A 重复；只是“新图能跑通”的定性证据，不是统计结论。
3. 候选窗只有 3 个尺度、每图约 230 个，**框的粒度就是 64/110/176 的网格**，任何方案都不可能给出更细的边界。
4. **HVRG 的 Set A 有 73 张图（fold1）来自方案自存预测**（本地缺修正协议 caption embedding，无法重算）；
   **HVRG 的 Set B 是 H0/D8 协议**（新图 caption 需重跑 4B，本机 6 GB 显存不允许），与 Set A 的 H7 不可直接比较。
5. **SP 交付的是替代权重**（base P2_dual），不是 SP 自训模型。
6. **GeoAurora-VL-v2 的 Set A 是用 `outer_fold` 重训的 5 个适配器**（方案只有 canonical 单划分权重）；
   其 Set A 分数不等于 canonical 模型对同一批图的打分。
7. 各方案分数是**未标定的 logit/margin**，跨方案**不可比数值大小**（例如 MSP 到 22.99，CDG 只有 0.7）。
8. 之前 `data_inference\` 里那份“全量 15,763 张”的推理**只有 ECPR 一家**，且其 150 张 GT 图读的是
   `boxed\`（框被画进像素）副本，分数不可用；本次没有沿用那份结果。
9. 各方案交付的是**“方案自认的主方法”**，不一定是“数字最高的变体”。例如 CDG 主配置 R2/T4 的 R@5@0.5=0.4007，
   而它的训练基线 E3 是 0.4635、非差分 R0/T4 是 0.4476；CSDM 主配置 D2 的 R@5@0.3 只有 0.6733，而它的非语言原型 D8 是 0.9533。
   如果你要的是“每个方案的最强数字”，用同一批脚本换个 `--method` 重跑即可（notes 里都写了怎么切）。
