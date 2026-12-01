# AuroraAlign-CDG — 顶层预测框推理说明（方案 id：`AuroraAlign-CDG`）

产物：`predict_boxes_all_schemes\preds\AuroraAlign-CDG_A.csv`（354 图 × 5 行）、
`preds\AuroraAlign-CDG_B.csv`（8 图 × 5 行）、本说明、`code\run_cdg.py`。
全流程纯 numpy（不 import torch、不用 GPU），单进程 CPU 约 100 s。

---

## 1. 选定配置：`R2 / T4 / raw`

| 项 | 取值 |
|---|---|
| 视觉参考 | **R2** 候选相关局部环参考（`k=6`, 半径 `[1.15, 2.6]×max(w,h)`, `IoU<0.05`, 最小中心距 `0.25×size`） |
| 查询方向 | **T4** 非语言区域原型方向 `w_f = l2(mean_{y=1} z − mean_{y=0} z)`，只用 `outer_fold ≠ f` 的区域 |
| 差分变体 | **raw**（`Δv` 不二次归一化） |
| 图像级判别阈值 | 不使用（本任务只交框和分数；报告里的 FPR 依赖内层验证阈值，未复核） |

### 为什么是它（而不是 E3 / R0-T4 / R2-T2）

先给结论：**方案自己的主结论是否定的**——跨模态双重差分没有带来可验证的定位收益。
`reports/FINAL_RESEARCH_CONCLUSIONS_中文.md` 第 7 行：“**候选相关视觉差分与科学文本差分都没有带来可验证的定位收益**……R2 反而更低……因此 **Gate 2 未通过**”；
`reports/frozen_differential_diagnostic.md` 第 68 行：“R2/T4 相对 R0/T0 的增益来自 T4 原型方向；在相同文本下候选相关参考并未超过固定/随机参考”；
`README.md` 第 72–73 行：`R2/T4 = 0.4007`，且 `R2/T4 vs R0/T4 Δ = −0.0436`，95% CI `[−0.0669, −0.0209]`（候选相关参考显著更差）。

在这个前提下，“最可辩护”的选取原则是：**保留方法定义里的两个差分**（候选相关视觉差分 + 一个非语言的原型差分），并选方案自己认定的最佳候选相关配置，而不是把视觉差分退化成“无参考”。

- ✅ **`R2/T4/raw`** = `results/phase2/summary.json` 的 `best_local` 字段（`recall@5_iou0.5=0.4007`, `mean_best_iou@5=0.4570`），即项目自认的“最佳候选相关方法”；
  `reports/frozen_differential_diagnostic.md` 第 32 行原文：“最佳候选相关方法：R2/T4/raw = 0.4007”。
  它同时是**唯一在 `results/phase2/frozen_differential_all_candidates.csv` 里保存了逐候选分数**（81,352 行）的配置，因此可以做到逐候选数值回归（见 §4）。
- ❌ `R0/T4`（`0.9583 / 0.4476 / 0.4972`，指标更高）把视觉差分设成“无参考”，已经不是 CDG 的双重差分，
  而是退化成“候选无关的非语言原型方向 + 余弦打分”（`README.md` 第 69 行称其“无需训练”），交付它会同时误报方法与负结果。
- ❌ `R2/T2`（`0.5648 / 0.1873 / 0.3355`）才是字面意义的“跨模态（文本）双重差分”，但它是方案里最差的差分配置之一（低于冻结基线 E0 的 `0.2109`），且没有保存逐候选分数、无法逐框核验；作为“主方法”交付会相当于只展示方法最差的一面。
- ❌ `E3`（训练类别原型，`recall@5_iou0.5 = 0.4635`，`README.md` 第 68 行）是**基线**，不是本方案的贡献；只在 §4(c) 用作管线交叉检查。
- ❌ `R4/T4`（`0.4541`，随机参考）是负对照，按定义不可交付。

参考（同表来自 `results/phase2/method_aggregate.csv`，5 折均值；IoU 阈值为 0.3 / 0.5）：

| 配置 | R@1@0.3 | R@5@0.3 | R@5@0.5 | Mean IoU@5 |
|---|---|---|---|---|
| **R2/T4/raw（交付）** | 0.6211 | 0.8725 | 0.4007 | 0.4570 |
| R0/T4/raw（无参考，非双重差分） | — | 0.9583 | 0.4476 | 0.4972 |
| R4/T4/raw（随机参考，负对照） | — | 0.9284 | 0.4541 | 0.4869 |
| R3/T4/raw（鲁棒环） | — | 0.9178 | 0.2640 | 0.4376 |
| R2/T2/raw（字面“跨模态”文本差分） | — | 0.5648 | 0.1873 | 0.3355 |
| R0/T0/raw（冻结基线 E0） | — | 0.6071 | 0.2109 | 0.3420 |
| E3（训练类别原型，基线） | — | — | 0.4635（README 5 折均值） | 0.4891（fold0） |

> R@1@0.3 只对交付配置是我从 `method_metrics.csv` 逐折重算的均值（该列不在 `method_aggregate.csv` 里），其余配置未重算，标“—”。
> R0/T4 与 R4/T4 都高于本交付配置，这正是方案“Gate 2 未通过”的具体形态；本文件如实交付方法自身的配置，并在 §7 记录该差距。

---

## 2. 打分公式

一句话：对每个候选窗 `i`，取它与 **R2 候选相关局部环参考** `r_i` 的视觉差分 `Δv_i = v_i − r_i`，
再与**训练折区域原型方向** `w_f` 做内积：

```
s_i = (v_i − r_i) · w_f
```

- `v_i`：共享冻结候选窗 embedding（2048 维，已 L2 归一化；354 图 / 81,352 窗）；
- `r_i`：与 `i` 中心距 ∈ `[1.15, 2.6]×max(box_w, box_h)`、`IoU<0.05`、中心距 ≥ `0.25×size` 的 **6 个候选**的 embedding 均值（再 L2 归一化），无合格邻居时回退到该 split 的候选均值；
- `w_f = l2(mean(z|y=1) − mean(z|y=0))`，`z` 为冻结区域 embedding，统计只用 `outer_fold ≠ f` 的 354 个区域中的训练折部分；
- `raw`：`Δv` 不再归一化；`T4` 是**非语言**的原型方向（不是文本差分）。

关键代码位置（本方案仓库内，读引用，未改动）：

| 组成 | 位置 |
|---|---|
| R2 局部环构造 / 邻居筛选 | `src/reference/local_reference.py:37`（`ring_indices`） |
| 参考聚合（均值 + 回退 + 离散度） | `src/reference/local_reference.py:102`（`aggregate`）、`:132`（`local_reference`） |
| T4 原型方向 | `src/text/semantic_contrast.py:44`（`prototype_direction`） |
| 差分打分（数学等价：`visual()` + `diff_score()`） | `src/models/differential_scorer.py:48,62` |
| 原始实验实现（交付代码逐行对齐） | `experiments/phase2_frozen_differential.py:145–158` |
| 本交付实现 | `predict_boxes_all_schemes/code/run_cdg.py`（`load_fold_directions` / `score_split` / `pooled_view` / `run_set_a` / `run_set_b`） |

拓扑后处理与其它方案一致：每图 `NMS(IoU=0.3)` 后取 top-5（`common_io.topk_boxes`）。

---

## 3. 权重 / checkpoint 与 sha256

本方案的主方法是**冻结**方法，**没有训练 checkpoint**：唯一的“权重”是从冻结缓存派生的 5 个方向向量 `w_f`（f=0..4）。
下表是全部输入产物的指纹（`Get-FileHash -Algorithm SHA256`，小写）：

| 角色 | 文件 | sha256 |
|---|---|---|
| `w_f` 来源（区域 embedding） | `AuroraAlign-CDG\data\embedding_cache\region_emb.npz` | `c2f0e70b8e1ee7f8927fdb93db3471c4cf47245b74bcd593b77747bdd4a7eaed` |
| `y` / `outer_fold`（区域表） | `AuroraAlign-CDG\data\manifests\region_manifest.csv` | `a6ba137f7e2f7e67409de60e388a1c3c47c9cdc229744df91c91b02d807f84f8` |
| 外层折划分 | `AuroraAlign-CDG\data\splits\fixed_outer_cv.csv` | `0a4d29c43f2a4b9546cebfeb6f587281ae3ae7b198260f1f89d296152da862d7` |
| 逐候选回归基准（方案自己的预测） | `AuroraAlign-CDG\results\phase2\frozen_differential_all_candidates.csv` | `ab32e5e0c2bb38848b89852e3fefb21b7bc1049afb940a75c8fef19305338555` |
| Set B 候选窗 embedding | `predict_boxes_all_schemes\data\setB_emb.npy` | `20a5b013c66cd0ec4a8ddf68b2c644bcbe265f0122baf8a97c90e28e119c5fc1` |
| Set B 候选窗索引 | `predict_boxes_all_schemes\data\setB_windows_index.csv` | `8ec92c0eb438e89144d71fd14b046d4a2d82d2120697303e75b80528a31b4113` |
| （仅 §4c 交叉检查用）E3 fold0 训练 checkpoint | `AuroraAlign-CDG\checkpoints\baseline\E3\fold0_seed0.pt` | `d09d4d175627d5a4274d322f010ed9a4258e933c01e31d7a486a62acee13212d` |

候选窗 embedding 本身来自共享缓存（`aurora_qwen_embedding_study\embeddings\patches\patches_{small,medium,large}.*`
+ `AuroraAlign\data\cached_embeddings\neg_windows_{small,medium,large}.*`），由 `common_io.load_candidates()` 按
`small→medium→large`、正样本缓存→负样本缓存顺序拼接、按 `patch_id` 去重、L2 归一化。

---

## 4. 数值复现（用本交付代码回归方案自己的记录）

### (a) 逐候选分数 + 逐框回归 —— vs `results/phase2/frozen_differential_all_candidates.csv`（`method=R2_T4_raw`）

| 检查项 | 结果 |
|---|---|
| 参考文件规模 | 81,352 行 / 354 图 / fold 0–4 |
| 我的分数与参考配对成功 | **81,352 / 81,352**（按 `fold+image_id+4 个框坐标` 一一匹配） |
| 逐候选分数差（绝对值）最大 | **4.8×10⁻⁸**（均值 3.9×10⁻⁹） |
| 每图 NMS top-5 完全一致的图数 | **354 / 354** |
| top-5 逐 rank 框 IoU 最小值 | **1.0** |
| top-5 逐 rank 分数差（绝对值）最大 | **4.1×10⁻⁸** |

满足契约（框 IoU = 1.0、|Δscore| < 1e-3），量级在 float32 存储舍入范围内。

### (b) 逐折指标回归 —— vs `results/phase2/method_metrics.csv`（`split=test, ref=R2, text=T4, variant=raw`）

| fold | R@1@0.3（我 / 记录） | R@5@0.3（我 / 记录） | R@5@0.5（我 / 记录） | Mean IoU@5（我 / 记录） | GT 图数 |
|---|---|---|---|---|---|
| 0 | 0.6842 / 0.6842 | 0.9737 / 0.9737 | 0.3421 / 0.3421 | 0.4632 / 0.4632 | 38 |
| 1 | 0.6053 / 0.6053 | 0.8158 / 0.8158 | 0.3421 / 0.3421 | 0.4281 / 0.4281 | 38 |
| 2 | 0.7097 / 0.7097 | 0.9032 / 0.9032 | 0.3871 / 0.3871 | 0.4654 / 0.4654 | 31 |
| 3 | 0.5294 / 0.5294 | 0.8235 / 0.8235 | 0.4706 / 0.4706 | 0.4597 / 0.4597 | 17 |
| 4 | 0.5769 / 0.5769 | 0.8462 / 0.8462 | 0.4615 / 0.4615 | 0.4685 / 0.4685 | 26 |

逐折全部逐位相同（Δ = 0.0000）。

### (c) 管线交叉检查（共享候选表 + NMS + 指标实现）

`code/smoke_cdg_e3.py` 用同一套候选表打分 + NMS + 指标复现方案训练基线 **E3 fold0**
`0.9737 / 0.7368 / 0.4891`，与 `results/phase0b/runs.csv`（E3/0/0）**完全一致** → 说明本文件所有差异都只能来自打分公式，而不是候选集/后处理。

---

## 5. Set A（354 图，out-of-fold）指标

交付口径 = 全部 354 张的 OOF 预测池化后、在 150 张有 GT 的图上用 `common_io.localisation_metrics` 计算；
方案报告口径 = 5 折指标的**算术平均**（`results/phase2/method_aggregate.csv`）。

| 指标 | 我算（pooled，354 图 / 150 GT） | 我算（5 折均值） | 方案记录（R2/T4/raw） | Δ（pooled vs 报告） |
|---|---|---|---|---|
| `recall@1_iou0.3` | **0.6333** | 0.6211 | 0.6211 | +0.0122 |
| `recall@5_iou0.3` | **0.8800** | 0.8725 | 0.8725 | +0.0075 |
| `recall@5_iou0.5`（项目主指标） | 0.3867 | 0.4007 | 0.4007 | −0.0140 |
| `mean_best_iou@5` | **0.4553** | 0.4570 | 0.4570 | −0.0017 |
| `pointing@5` | 0.9800 | 0.9777 | — | — |

说明（为什么 pooled 与报告有 ±0.014 的差，而这不是复现失败）：
报告数字是**每折先算再平均**，每折 GT 图数不等（38/38/31/17/26）；pooled 把 150 张图等权。
把口径统一成“5 折均值”后，四个指标与方案记录**完全相同（Δ=0.0000）**，且 §4(b) 的逐折数字逐位一致，
所以 pooled 与报告的差异完全由折加权方式解释，不是数值错误。

---

## 6. Set B（8 张新图）

| 项 | 结果 |
|---|---|
| 是否完成 | **完成**：8/8 图，`preds\AuroraAlign-CDG_B.csv` 共 40 行（每图 5 行） |
| 候选窗来源 | 共享缓存 `data\setB_windows_index.csv`（4,410 窗）+ `data\setB_emb.npy`（已 L2 归一化） |
| 协议 | **5 折分数平均**：`s = Δv · mean_f(w_f)`；`Δv` 与 R2 参考只用 Set B 自身候选几何构造 |
| `fold` 列 | `-1`；`seed` 列 `0` |

为什么是“5 折方向平均”而不是单一模型：本方法是冻结方法，没有 `fold` 专属的 checkpoint，
五折之间唯一变化的量就是训练折集合决定的 `w_f`；因此契约里“5 个 fold checkpoint 分数平均”
在这里的自然对应物就是 5 个 `w_f` 的分数平均（等价于对 `w_f` 取均值后线性打分，因为 `Δv` 与折无关）。

---

## 7. 偏离、风险、未完成项（重要）

1. **R2 的参考环实际是“跨图”的（实现层缺陷，已在交付里保留）。**
   `ring_indices` 是在被评测 split 的**拼接 box 数组**上算中心距/IoU 的，而不同图的窗口共用同一像素坐标系，
   于是“邻居”绝大多数来自**别的图**。实测：Set A fold0 的 93,822 个参考里 92,442 个（**98.5%**）来自其它图；
   Set B 为 **70.6%**。也就是说 R2 实际做的是“与该 split 的跨图 patch 均值做差分”，这既解释了它为什么
   打不过 `R0/T4`，也是方法可辩护性的硬伤。我按项目原样交付（否则无法做 §4 的数值复现）。
   **消融**：把参考环限制在**同图内**（更符合方法原意）后，Set A pooled OOF 为
   `R@1@0.3=0.6133 / R@5@0.3=0.9200 / R@5@0.5=0.4200 / mean_best_iou@5=0.4800`——
   仍低于 `R0/T4`（`0.9583 / 0.4476 / 0.4972`），说明报告的否定结论对这一修正**稳健**。
2. **参考选择对候选池顺序敏感（排序脆弱）。** 同一候选集若按“图像分组”池化而不是按“候选表顺序”池化，
   NMS top-5 只有 **5/354** 张图保持一致（逐候选最大 |Δscore| 0.26，top-5 上 0.15）。原因是共享多尺度网格产生大量**精确并列距离**，
   `argsort` 的稳定顺序决定取哪 6 个参考。交付文件使用**候选表顺序**（= `phase2` 的实现），并已用 §4 证明逐候选可复现。
   复跑时**不要改变 `load_candidates()` 的拼接/去重顺序**，否则结果会漂移而不再是方案的记录值。
3. **交付配置不是方案里分最高的冻结配置**：`R0/T4` 0.4476、`R4/T4` 0.4541、训练基线 `E3` 0.4635（R@5@0.5）都高于
   本交付的 0.4007。这是方案自身 Gate 2 未通过的如实体现（见 §1），不是复现失败；如果要“最高分”，应把本方案换成
   `E3`（但那属于基线，不属于 CDG 的贡献）。
4. **未复核图像级判别指标**（FPR / 阈值 / ROC）：交付只含框与分数。报告里的 `FPR=0.3038`、`threshold=0.42`
   依赖内层验证折选阈值，本任务不需要，故未重算，未在 notes 中冒称已核验。
5. **Set B 跨尺寸**：8 张图原始分辨率不同（本文件里坐标最大到 935px），却与 Set A 一样在同一拼接环上找参考
   （即第 1 条的缺陷在 B 上更不合理）。为与 Set A 协议一致而保留；Set B 无 GT，无法给出指标。
6. 本方法无 `seed` 维度（完全确定性）；`seed` 列固定写 0。交付未使用 GPU、未使用 torch。
7. 未提交任何修改到 `AuroraAlign-CDG` 方案目录（只读引用），所有代码与产物都在
   `predict_boxes_all_schemes\` 下。

---

## 8. 复跑方法

```powershell
$py='D:\success\.venv\Scripts\python.exe'; $env:PYTHONUTF8='1'
Start-Process -FilePath $py -ArgumentList 'D:\success\predict_boxes_all_schemes\code\run_cdg.py' `
  -RedirectStandardOutput D:\success\tmp\_cdg.out -RedirectStandardError D:\success\tmp\_cdg.err `
  -NoNewWindow -Wait
Get-Content D:\success\tmp\_cdg.out
```

输出末尾打印 `setA_pooled_oof`、`setA_per_fold`、`setA_fold_mean`、`reproduction_vs_phase2_saved`、
`ablation_per_image_rings`、`setB` 与写盘统计，最后一行 `CDG_OK` 表示成功。
