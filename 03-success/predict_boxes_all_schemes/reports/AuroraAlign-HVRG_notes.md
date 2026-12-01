# AuroraAlign-HVRG — 预测框复现记录（Set A / Set B）

> 生成代码：`code/run_hvrg.py`（本次运行日志 `tmp/_hvrg.out`，结构化校验 `reports/_hvrg_run.json`）。
> 调度遵循 CONTRACT §1：`Start-Process` 调 `D:\success\.venv\Scripts\python.exe`，纯 CPU，
> `torch.set_num_threads(4)`；未连接/下载任何远程权重（`cloud_weight_manifest.json` 未使用）。

## 0. 一句话结论

- **H0 / D8 条件完全可复现**：用本机 CDG `E3` 权重重算 D8，354/354 张图的 top-5 框与方案自存 H0 预测一致，
  分数最大差 `7.8e-07`；HVRG 报告里的 H0 指标可逐位复现。
- **H7（层次描述融合）不能在本机完整重算**：缺的是*修正协议*的 caption embedding
  （云端 `patch_H_emb.npz` / `patch_H9_emb.npz` / `science_emb.npz` 没有回传；本机 `data/caption_embeddings/`
  是修正前旧缓存）。H7 只有 fold 1 用 λ=0.5，这 73 张图直接采用方案自己保存的云端 H7 预测；
  其余 4 折 λ=0，H7 与 H0 完全相同（281/281 框一致）。
- 因此 `preds/AuroraAlign-HVRG_A.csv` 交付的是**方案自己的 H7 输出**：281 张由本脚本重算，
  73 张从 `runs/seed0_box_review_20261115/predictions.csv` 导入（已在 §7 标注）。
- `preds/AuroraAlign-HVRG_B.csv` 只给 **H0/D8 5 折平均**：新图的 H caption 需要重跑 4B，本次不允许 GPU，
  所以 Set B **不是 H7 条件**，不可与 Set A 的 H7 数字直接比较。

## 1. 选定配置与依据

选定条件（方案最终条件，setting B、seed 0）：

| 项 | 值 |
|---|---|
| 方法条件 | **H7** = D8 + λ · z_H(caption margin)，Setting B（全候选池，未描述候选保留 D8） |
| 每折 λ（内层验证选择） | fold0=0.0, fold1=0.5, fold2=0.0, fold3=0.0, fold4=0.0 |
| seed | 0（方案只完成了 seed0 的五折；`results/phase8/full_cv_check.json` 里 `complete_three_seed_study=false`） |

依据（原话位置）：

- `README.md` L3–4：“本项目按 `D:/success/task003.md` 修正候选选择、结构化生成、冻结重排序和门控流程。
  旧实验保留在原 `data/`、`results/`、`reports/`；**旧结果不能视为修正协议的验证结果**。”
- `README.md` L11–12：“当前 seed0 各折内层验证选定：(0:20,S3)、(1:10,S0)、(2:10,S0)、(3:20,S0)、(4:30,S0)。”
  “新 4B 全量描述、真实 2B 重新编码、完整重排序、门控及五折三种子未重新执行；不能沿用旧指标。”
- `configs/fusion.yaml` L2–9：`lambda_grid: [0.0,0.1,0.25,0.5,1.0,2.0]`，`settings A/B`，
  `lambda_and_detection_threshold_selection: inner_val_only`。
- `runs/cloud_seed0_review_20261115/reports/frozen_reranking_results.md`（本次采用的云端 seed0 结果表）：
  setting B 的 H0 与 H7 行；`results/phase6/selected_parameters.json` 给出每折 λ。
- `runs/cloud_seed0_review_20261115/reports/FINAL_RESEARCH_CONCLUSIONS_中文.md` L354–363 与
  `results/phase8/full_cv_check.json`：seed0 五折已执行，三种子未完成。

为什么是 H7 而不是 H0：HVRG 的**方案贡献就是层次描述重排序**；H0 = D8 恰是 CDG `E3` 基线分数，
若交付 H0，HVRG 会退化成另一个方案（CDG）的复本。方案自己的结论是 λ 内层选择大多为 0、H7 没有超过 D8，
这是负结果，但 H7 才是它的最终条件。

## 2. checkpoint 与 sha256

`AuroraAlign-HVRG/checkpoints/` 为空；HVRG 自己不训练新权重，D8 分数来自 CDG `baseline/E3` 的 5 个 fold 检查点。

| 文件 | sha256 |
|---|---|
| `AuroraAlign-CDG/checkpoints/baseline/E3/fold0_seed0.pt` | `d09d4d175627d5a4274d322f010ed9a4258e933c01e31d7a486a62acee13212d` |
| `.../fold1_seed0.pt` | `17aa31e610f5734c6b5a9ddfe0a41421f659b9669177619cdaecc08a1cec02dc` |
| `.../fold2_seed0.pt` | `83c4f6f90919f4d59a929efd388a5301e045cb0d3856d0166417ace27e49c1eb` |
| `.../fold3_seed0.pt` | `60b135ec3f02a9da4608c1ac8f57a02f49f0b2f8af8fd834cc545592c08ac80d` |
| `.../fold4_seed0.pt` | `8f1f14e6be65e693498358fb8c031fec243b462f8ebb13f70baf518f9f60850d` |

这 5 个 sha256 与 `runs/cloud_seed0_review_20261115/results/d8_scores/fold{0..4}_seed0_*.json` 里记录的
`checkpoint_sha256` **逐一相同**（脚本运行时打印并写入 `_hvrg_run.json`），说明本机权重就是云端打分用的权重。

## 3. 打分公式与代码位置

**H0（D8）**

```
D8(z) = < g_I(z), p+ > - < g_I(z), p- >
s_H0(z) = ( D8(z) - μ_fold ) / σ_fold
```

- `g_I` = 图像侧 residual adapter（检查点 state_dict 的 `image.*`），`p+/p-` = 两个类原型（`pos`/`neg`）。
  实现：`AuroraAlign-HVRG/src/models/d8.py` L26–35。
- `μ/σ` 来自每折内层训练集拟合的标定（`src/hvrg_utils/protocol.py` L57–66 `Calibration`），
  存于 `runs/cloud_seed0_review_20261115/results/phase6/calibration.json`。
- 本脚本：`d8_recompute()`（L80–95）逐折从检查点重算，`run_set_a()` 里套用标定后 `topk_boxes(k=5, iou=0.3)`。

**H7（层次描述融合）**

```
s_H7(z) = s_H0(z) + λ_fold · z_H( m_H(z) )        （只对池内“已描述”候选）
m_H(z) = e_H · mean(T_pos) - e_H · mean(T_neg)     （112 条科学文本，正/负极性）
```

- 实现：`experiments/phase6_frozen_reranking.py` L27（margin）、L78–87（`base += lam*delta`，Setting B 下
  未描述候选用同一标定 D8 分数）、L106–110（每折只用 inner validation 选 λ）。
- λ 表：`results/phase6/selected_parameters.json`（`B|H7|fold`）。

## 4. 数值复现结果

| 检查 | 结果 |
|---|---|
| D8 缓存 vs 从检查点重算（5 折） | max\|Δ\| = 1.42e-06 / 3.23e-06 / 3.19e-06 **3.93e-06** / 7.99e-06（corr≈1.0） |
| H0 重算 vs 方案自存 H0（354 图） | **354/354** top-5 框完全一致；max\|Δscore\| = **7.81e-07**；失败 0 |
| H7 vs H0（λ=0 的 4 折） | fold0 68/68、fold2 73/73、fold3 73/73、fold4 67/67 框一致（合计 **281/281**） |
| H7 fold1（λ=0.5，73 图） | **不能重算**，采用方案自存 H7 预测（见 §7） |
| H7 指标（自存预测，5 折 macro） | 本脚本 **0.4497 / 0.3561 / 0.5045** vs 报告 **0.449672 / 0.356107 / 0.504591** |
| H0 指标（重算，5 折 macro） | 本脚本 **0.4760 / 0.3561 / 0.5096** vs 报告 **0.475988 / 0.356107 / 0.509624** |

（指标列顺序：`recall@5_iou0.5` / `recall@1_iou0.5` / `mean_best_iou@5`，与 HVRG 报告定义一致；
报告值见 `runs/cloud_seed0_review_20261115/reports/frozen_reranking_results.md` 的 setting B `H0`/`H7` 行。）

## 5. Set A OOF 指标（CONTRACT 定义：150 张有 GT 图，IoU 0.3）

| 交付/条件 | recall@1_iou0.3 | recall@5_iou0.3 | mean_best_iou@5 | （参考）recall@5_iou0.5 |
|---|---|---|---|---|
| **H7（交付 CSV）** | **0.7333** | **0.9467** | **0.5016** | 0.4267 |
| H0（同一脚本重算，未交付） | 0.7200 | 0.9533 | 0.5081 | 0.4600 |
| H7 五折 macro（同表 §4） | 0.7288 | 0.9502 | 0.5045 | 0.4497 |
| H0 五折 macro（同表 §4） | 0.7182 | 0.9555 | 0.5096 | 0.4760 |

说明：CONTRACT 的 `localisation_metrics` 是 354 图中 150 张有 GT 图的 pooled 指标；HVRG 报告是
**5 折 macro 平均、阈值 IoU 0.5**。两者定义不同，所以表中同时给出 0.5 一列供核对；
macro 行与报告数字逐位一致，说明打分、阈值、折划分都复现了。

## 6. Set B

- 文件：`preds/AuroraAlign-HVRG_B.csv`，8 张图 × 5 行 = 40 行，`fold=-1`，`seed=-1`。
- 协议：H0/D8 **原始分数**在 5 个 fold 检查点上平均（`np.mean([scorer_i(z)...])`），再按每图 NMS(0.3) top-5。
- **条件不同**：H7 需要每张新图的候选窗 caption embedding，必须重跑 Qwen3-VL-4B（本任务禁止 GPU），
  所以 Set B 只有 D8 基线。把 `AuroraAlign-HVRG_B` 与 `AuroraAlign-HVRG_A` 直接对比是**错误**的。
- 8 张新图均无 GT，未计算任何指标。

## 7. 缺什么、偏离与风险（诚实性说明，CONTRACT §5.3）

**无法重算 H7 的具体缺口（逐项核对过）**

1. 云端修正协议的 caption embedding 没回传。`runs/cloud_seed0_review_20261115/state/embed.json` 记录
   `data/caption_embeddings/patch_H_emb.npz` 的 sha256 是 `d736b52d…`、`patch_H9_emb.npz` 是 `8ab2ce5a…`、
   `science_emb.npz` 是 `387565b3…`；本机 `AuroraAlign-HVRG/data/caption_embeddings/` 里
   `patch_H_emb.npz` 的 sha256 是 `4163f671…`，且没有 `patch_H9_emb.npz` / `science_emb.npz`。
2. 本机这份是**修正前旧缓存**：`data/caption_embeddings/meta.json` 没有 `protocol` 字段；
   `data/patch_captions/patch_captions.csv`（2454 行）没有 `protocol`/`schema_success` 列，
   `phase6.load_inputs()` 的 `require_caption_table()` 会按设计直接拒绝旧缓存。
3. 云端回传包 `cloud_deploy/observations/seed0_review_results.tar.gz` 共 89 个成员，
   只有 `reports/ results/ figures/ state/`，**不含** `data/caption_embeddings/`；`results/phase6/calibration.json`
   有每折标定参数，但没有 H 描述向量本身。
4. 用旧版 `patch_H_emb.npz` 试算 fold1（λ=0.5）：73 张图里 540 个池内候选根本没有对应 embedding，
   只有 5/73 张碰巧一致 → 旧缓存不能替代，已放弃。
5. 重跑 4B 生成 = 本任务明确不允许（另一进程占显存、禁止 GPU），且 4B 在 CPU 上不可行。

**因此的偏离**

- `A` 文件 fold1 的 73 张图从方案自存 `runs/seed0_box_review_20261115/predictions.csv`（method=`H7`）
  原样导入；该文件是方案“已完成云端推理的可视化导出，没有重新调用模型或训练”（其 `README_中文.md` L5），
  即方案自己认可的最可信逐图预测。其余 281 张由本脚本重算并与 H0 对齐验证。
- 交付的 H7 分数 = 方案标定后的分数（D8 标定 + λ 融合），不是原始 D8 分数；与方案 CSV 数值一致（≤7.8e-07）。
- 未使用可靠性门控（`gate_learned`）：方案自己的 Gate 3/4/5 未通过
  （`FINAL_RESEARCH_CONCLUSIONS_中文.md` §2），且门控 AUC≈0.5、没有可用信号。
- 只交付 seed0；方案未完成三 seed 研究（`results/phase8/full_cv_check.json`），无法做 seed 平均。

**风险**

- 因 4/5 折 λ=0，HVRG 的 281/354 张框与 CDG `E3`（D8）基线**完全相同**——这不是错误，而是方案
  “层次描述没有超过 D8”的负结果本身。
- 若上层需要用纯本脚本重算的 H7 全量结果，需要补回 `patch_H_emb.npz`、`patch_H9_emb.npz`、
  `science_emb.npz`（修正协议版本）后重跑 `run_hvrg.py`；本机当前做不到。
