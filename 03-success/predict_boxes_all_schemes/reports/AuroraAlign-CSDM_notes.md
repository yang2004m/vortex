# AuroraAlign-CSDM — 预测框统一推理 notes

方案目录 `D:\success\AuroraAlign-CSDM`；scheme id `AuroraAlign-CSDM`；
输出 `preds\AuroraAlign-CSDM_A.csv`、`preds\AuroraAlign-CSDM_B.csv`；代码 `code\run_csdm.py`。

---

## 1. 选定方法配置：D2 “Fixed Common Subspace + Spectral”（CSDM 本体）

| 项目 | 值 |
|---|---|
| method id | `D2`（`src/training/specs.py` `METHODS["D2"]`，desc = `fixed Uc, W = I + Uc diag(a tanh q) Uc^T (k params)`） |
| kind | `csdm`，variant `D2`（`src/models/csdm.py::CSDM`） |
| 公共子空间 Uc | 每折独立，`data/metadata/chosen_projection.json`（内层验证选出）：fold0/1/2 = C2 k=4，fold3 = C1 k=16，fold4 = C1 k=64 |
| 可学习参数 | 只有谱向量 `q`（k 个，k = 4/4/4/16/64）；`a = 0.8` 固定 |
| 图像-文本映射 | 同一 W 作用于两侧（shared mapping），输出 L2 归一化 |
| 打分 | `s(z) = logsumexp_{t∈pos}(cos(Wz, Wt)/τ) − logsumexp_{t∈neg}(cos(Wz, Wt)/τ)`，τ = 0.07，pos 36 / neg 53 条文本 |

**为什么是 D2（引用位置）**

- `README.md` §5 表格第 3 行 / `reports/localization_results.md` §1 第 3 行：
  “`D2 | Fixed Common Subspace + Spectral | 0.2484 | 0.3616 | 0.408`”——D2 是方案**唯一**直接检验其核心假设
  （“冻结特征中存在应当被抑制的公共方向”）的配置；D3 把子空间放成可学习、D5/D6 加残差 Adapter、D7/D7s 是普通
  Adapter/秩一映射对照，D8 完全不用文本。方案名 “common–specific subspace disentanglement” 对应的就是 D2。
- `reports/FINAL_RESEARCH_CONCLUSIONS_中文.md` §0：“在本数据与弱标签条件下，**公共—特异子空间解耦没有带来可验证的
  定位收益**：D2 = 0.2484 vs D0 = 0.3802”，§2 四层判据 Layer 3 不成立。
- `reports/ablation_study.md` §4 第 1 条：“**最强方法是非语言原型 D8**（R@5@0.5 = 0.4941）”。
- `README.md` §5 表格：D8 0.4941 最强，但它是**非语言类别原型**（`kind: prototype`，无文本、无公共/特异子空间分解），
  属于方案的强基线而非 CSDM 方法。因此本方案代表配置取 **D2**，D8/D6/D7s 的指标只作参考（见 §5.3）。

> **重要 caveat**：D2 的定位性能明显低于其它方案（R@5@0.3 ≈ 0.67，多数方案 ≈ 0.95）。这不是推理错误——方案自己的
> 最终结论就是“解耦无收益”的负结果，逐折、逐 seed 均已精确复现（§4、§5）。若要按“最强方法”对比，按 §8 的
> `Start-Process` 写法加 `--method D8` 即可在同一套代码下重出 D8 的框（会覆盖同名 CSV）。

---

## 2. checkpoint 与 sha256

全部来自 `D:\success\AuroraAlign-CSDM\checkpoints\full\D2\`（`Get-FileHash -Algorithm SHA256`）：

| 文件 | 大小 | sha256 |
|---|---|---|
| `fold0_seed0.pt` | 34,608 | `ee27df0719781c392274f54533c72dc4f4f0d6bb8527983cfbbb67c5de31bbe0` |
| `fold1_seed0.pt` | 34,608 | `52f796f98768bffa8aaf993ee66d9d3984bbc08dbb20646f41c52a9214e7da1a` |
| `fold2_seed0.pt` | 34,608 | `a31b25fea975a8a2e151ad2ab48b091f1164b8f13ce7fa928c980c9605446c3c` |
| `fold3_seed0.pt` | 132,976 | `8ff7ef39491de231c4140fcc14451d8db4883b69a8f8d3b5e863c7caa67b30b6` |
| `fold4_seed0.pt` | 526,384 | `37e14e56cc24b740363aab42eca3edf74cc41bd4254fd6dc05ca23a5d67c4dff` |

state_dict 只有两个张量：`spectral.q`（k 维）与 **`spectral.Uc`（2048×k，buffer）**——Uc 随 checkpoint 一起保存，
所以推理不需要重跑 SVD；`training.cv.load_checkpoint` 会先用训练折重建 Uc 再被 checkpoint 内的 buffer 覆盖。
文件大小差异来自 k（4/4/4/16/64）。同目录 `fold*_seed0.json` 记录超参：fold0/1/2 = `lr 0.003, lam_a 1.0`，
fold3/4 = `lr 3e-4, lam_a 0.25`，`best_epoch` = 69/29/59/39/39。

**未使用** `checkpoints\baseline\D2`（同配置的 baseline 复现集），也未使用 `checkpoints\pilot`（单折 pilot）。

---

## 3. 打分公式与代码位置

一句话：**候选窗 z 与 36 条正文本、53 条负文本先过同一个谱映射 `W = I + Uc·diag(a·tanh q)·Ucᵀ`，再用
`logsumexp(cos(Wz,Wt)/τ)` 的正负类别差作为候选窗分数；每图按分数降序做 IoU 0.3 NMS 取 top-5。**

- 映射：`src/subspace/spectral_mapping.py:40-42`（`SpectralMapping.forward`），`src/models/csdm.py:114-124`（`project_image`）
- 打分：`src/training/scorer.py:58-77`（`Scorer.score_embeddings`，logsumexp 聚合，τ 来自 `configs/model.yaml::scoring.temperature`）
- 文本端：`src/training/scorer.py:28-37`（`_adapted_texts`，正负文本按 polarity 取 `pos_cols/neg_cols`，36/53）
- 候选表：`src/data/candidates.py:70-101`（`load_candidates`，small→medium→large，patches→neg_windows，按 `patch_id` 去重，L2 归一化）
- NMS/top-5：`src/data/candidates.py:117-141`（与 `common_io.topk_boxes` 同一算法，IoU 0.3，k=5）
- 入口：`code\run_csdm.py`（`--stage A|B|all|verify`，CPU，`CUDA_VISIBLE_DEVICES=""`，`torch.set_num_threads(4)`）

推理时**没有**任何阈值/拒检参与选框（`above_threshold` 只影响图像级 FPR，不影响 top-5）。

---

## 4. 数值复现（与方案自己保存的逐图预测对比）

回归对象：`results/phase4/predictions/D2/fold*_seed0.csv`（每图全部候选及分数）、
`predictions/topk_predictions.csv`（method=D2，5 折 × 3 seeds 的 top-5、image_score）。

| 对比 | 结果 |
|---|---|
| top-5 框完全一致（IoU = 1.0，坐标 atol=1e-6）vs `results/phase4/predictions/D2` | **354 / 354 张图** |
| top-5 框完全一致 vs `predictions/topk_predictions.csv` | **354 / 354 张图** |
| 逐候选分数最大绝对差（box 对齐后） | **1.9 × 10⁻⁶**（仅来自 CSV 6 位小数舍入，远小于 1e-3 要求） |
| image_score（= top-1 分数） | 同上，≤ 1.9e-6 |
| 逐 run 指标复现 vs `results/phase4/runs_all.csv`（5 折 × 3 seeds = 15 run） | **15 / 15 完全一致，最大 |Δ| = 0.0000** |

15 个 run 的三项指标（复现值 = 方案记录值，全部相同）：

| fold | seed | R@5@0.5 | R@5@0.3 | mean_best_iou@5 |
|---|---|---|---|---|
| 0 | 0/1/2 | 0.2105 | 0.7895 / 0.8158 / 0.7895 | 0.4025 / 0.4095 / 0.4025 |
| 1 | 0/1/2 | 0.2632 | 0.6579 | 0.3529 / 0.3500 / 0.3500 |
| 2 | 0/1/2 | 0.3226 | 0.6774 / 0.6452 / 0.6774 | 0.3655 / 0.3536 / 0.3655 |
| 3 | 0/1/2 | 0.1765 | 0.4706 | 0.2968 |
| 4 | 0/1/2 | 0.2692 | 0.6538 | 0.3940 |

**候选缓存对齐**：本方案 `src/data/candidates.py::load_candidates` 与共享 `common_io.load_candidates` 得到的表
**完全相同**——81,352 行、354 张图、逐图框集合 0 处不一致、坐标最大差 0。逐图候选数 224–230（中位数 230），
不是 CONTRACT 写的 234/图：冻结缓存本身（`patches_*` + `neg_windows_*`，按 `patch_id` 去重后）就是 230/图，
这是**所有方案共用**的事实，不是 CSDM 特有偏差（例如 `c_N20031225G132630` 原始 165+49+16 = 230 行，去重后仍 230）。
因此 Set A 的框与共享缓存完全对齐，无“用方案自身缓存替代共享缓存”的情况。

---

## 5. Set A 指标（OOF，354 张，按 `outer_fold` 由该折 checkpoint 打分，seed 0）

### 5.1 我算的（`common_io.localisation_metrics`）

整集 pooled OOF（150 张有 GT）：

| 指标 | 值 |
|---|---|
| recall@1_iou0.3 | **0.3600** |
| recall@5_iou0.3 | **0.6733** |
| recall@5_iou0.5 | **0.2533** |
| mean_best_iou@5 | **0.3689** |
| pointing@1 / pointing@5 | 0.6400 / 0.9400 |

逐折（每折只统计该折 test 图像）：

| fold | 图像 | 正样本 | R@5@0.5 | R@5@0.3 | mean IoU@5 |
|---|---|---|---|---|---|
| 0 | 68 | 38 | 0.2105 | 0.7895 | 0.4025 |
| 1 | 73 | 38 | 0.2632 | 0.6579 | 0.3529 |
| 2 | 73 | 31 | 0.3226 | 0.6774 | 0.3655 |
| 3 | 73 | 17 | 0.1765 | 0.4706 | 0.2968 |
| 4 | 67 | 26 | 0.2692 | 0.6538 | 0.3940 |

### 5.2 与方案报告对比

方案 `results/final_comparison.csv` / `reports/localization_results.md` 的 D2 数字是 **5 折 × 3 seeds 共 15 个 run
的均值**（不是 pooled），所以正确的对照是“折均值”：

| 指标 | 我的 fold-mean（seed 0） | 我的 pooled OOF | 方案报告（15-run mean） | 差（fold-mean − 报告） |
|---|---|---|---|---|
| recall@1_iou0.3 | 0.3272 | 0.3600 | 0.3255 | **+0.0017** |
| recall@1_iou0.5 | 0.0900 | 0.1000 | 0.0902 | **−0.0002** |
| recall@5_iou0.5 | 0.2484 | 0.2533 | 0.2484 | **0.0000** |
| recall@5_iou0.3 | 0.6498 | 0.6733 | 0.6494 | **+0.0004** |
| mean_best_iou@5 | 0.3623 | 0.3689 | 0.3616 | **+0.0007** |

即全部落 ±0.01 内（实际 ≤ 0.002）。pooled 与报告值的差（+0.005 ~ +0.024）**只**来自
各折正样本数不等（38/38/31/17/26）：pooled 是加权平均，报告是折间等权平均。
（报告的 15-run mean 由 `results/phase4/runs_all.csv` 的 D2 行直接算得；`recall@1` 不在
`results/final_comparison.csv` 里，但 `runs_all.csv` 有该列，故可对比。）

### 5.3 参考：同代码下其它方法（同一候选表、同一 OOF 协议，seed 0，仅指标、未写文件）

| method | R@5@0.3 | R@5@0.5 | mean IoU@5 | 说明 |
|---|---|---|---|---|
| **D2（交付）** | 0.6733 | 0.2533 | 0.3689 | CSDM 本体 |
| D6 共享映射+双端残差 | 0.9333 | 0.4400 | 0.4910 | |
| D7s 秩一映射 | 0.9533 | 0.4600 | 0.5014 | |
| D8 非语言原型 | 0.9533 | 0.4533 | 0.5050 | 方案报告最强，但不是 CSDM |

（这些 pooled 值同样比报告折均值高 ~0.005–0.02，原因同上。）

---

## 6. Set B（8 张新图）——已完成

| 项目 | 内容 |
|---|---|
| 候选窗 | 共享缓存 `data\setB_windows_index.csv` + `data\setB_emb.npy`（4,410 窗 / 8 图，L2 已归一化，列与 Set A 一致） |
| 协议 | CONTRACT §3：**5 个 fold checkpoint 的分数平均**，`s̄(z) = mean_f s_f(z)`，f = 0..4，seed 0；再按 IoU 0.3 NMS 取 top-5 |
| 输出 | `preds\AuroraAlign-CSDM_B.csv`，8 图 × 5 行 = 40 行，`fold = -1`，`seed = 0` |
| 未做 | Set B 没有 GT，故不报指标 |

---

## 7. 偏离、风险、未完成项

1. **方法选择偏离“最强”**：交付用 D2（方案本体）而非 D8（报告最强）。理由见 §1；如果上层按“每方案取最强”口径，
   请告知，`code\run_csdm.py --method D8` 可重出（同一脚本、同一验证逻辑），但 D8 不使用文本、也不做子空间分解，
   与“视-语对齐”主题不一致。
2. **D2 本身是负结果**：R@5@0.5 ≈ 0.25，明显低于其它方案；这不是本脚本的推理缺陷（逐 run 精确复现），
   而是方案 `FINAL_RESEARCH_CONCLUSIONS_中文.md` 的结论（“公共方向同时承载定位信息，抑制它反而有害”）。
   可视化时 CSDM 的框会比别的方案差很多，属预期。
3. **候选数 224–230/图（不是 234）**：见 §4 末段；这是共享冻结缓存的真实内容，与本方案无关。
4. **Set B 的窗网格是新的**（4,410/8 图 ≈ 551 窗/图，明显比 Set A 的 230 密，编码脚本按新图尺寸另建网格）。
   5 折模型的 Uc 只在 Set A 的 440×440 网格上验证过，跨网格/跨域的分数分布可能偏移（Set B top-1 分数 0.02–0.44，
   比 Set A 分布更集中），仅作定性可视化用。
5. **折均值 vs pooled 的差异**（≤ 0.024）已在 §5.2 说明，勿把它当作复现失败。
6. 未使用 GPU（`CUDA_VISIBLE_DEVICES=""`，`torch.set_num_threads(4)`），全流程 CPU，Set A + Set B + 15-run 验证约 2 分钟。
7. `reports\` 目录在方案里是全套中文报告，本 notes 只引用其数字，未修改方案目录任何文件。

---

## 8. 复现命令

```powershell
$py='D:\success\.venv\Scripts\python.exe'; $env:PYTHONUTF8='1'
Start-Process -FilePath $py `
  -ArgumentList 'D:\success\predict_boxes_all_schemes\code\run_csdm.py','--stage','all' `
  -RedirectStandardOutput D:\success\tmp\_csdm_all.out `
  -RedirectStandardError  D:\success\tmp\_csdm.err `
  -NoNewWindow -Wait
Get-Content D:\success\tmp\_csdm_all.out
```

结构自检（行数/rank/分数单调/框在界内/fold 归属）用共享 `code\verify.py` 的 `audit()`，
本方案结果：Set A 354 图 1770 行、Set B 8 图 40 行，**无任何问题**（fold 列 0–4 与清单一致，Set B 全 -1）。
