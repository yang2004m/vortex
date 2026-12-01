# GeoAurora-VL-v2 — 统一预测框推理说明（notes）

方案 id：`GeoAurora-VL-v2`　工作目录：`D:\success\GeoAurora-VL-v2`（只读）
推理代码：`D:\success\predict_boxes_all_schemes\code\run_geoa_v2.py`
输出：`preds\GeoAurora-VL-v2_A.csv`（354 图 × 5 行）、`preds\GeoAurora-VL-v2_B.csv`（8 图 × 5 行）

> 一句话：冻结 Qwen3-VL-Embedding-2B（2048 维）+ 轻量残差跨模态投影器，窗口分数 = 形态文本正/负原型的
> 平滑最大相似度之差 `s_pos − s_neg`；本方案**没有** `checkpoints\`，权重在 `results\phase3_training\E*_*_seed*.pt`，
> 全部在 CPU 上打分（`torch.set_num_threads(4)`，无 GPU）。

---

## 1. 选定的方法配置：`E3_dual_hard`，seed = 1

| 项目 | 值 | 依据 |
|---|---|---|
| config | `E3_dual_hard`（双端残差投影 + 困难负样本加权） | 见下 |
| seed | 1 | 方案自己写 `test_predictions.csv` 用的就是 seed 1 |
| 可训练参数 | 2,102,785 | `results/phase3_training/training_report.csv` |
| 训练耗时 | 11.5 s / 折（CPU） | 同上（本机复现 26–32 s，含数据装配） |
| 损失 | `L = L_cls(按困难负样本加权)`；无一致性、无几何项 | `src/train/pipeline.py:61-72` 的 `CONFIGS` |

**为什么是 E3（而不是 E1/E2/E4/E5）**

1. `reports/V2_Comparison.md:15`（主表，测试集 3 seeds 均值±std）：
   `E3_dual_hard | R@1 0.633±0.033 | R@5@0.3 0.956±0.019 | R@5@0.5 0.400±0.033 | Mean IoU 0.497±0.010 | Pointing@1 0.811 | FPR 0.252`
   —— R@5@0.5 与 Mean Best IoU 在 E1–E5 中**最好**（E1 0.356/0.482、E2 0.378/0.482、E4 0.289/0.463、E5 0.300/0.455），
   R@5@0.3 与 E1 并列最高。
2. `reports/V2_Comparison.md:34` 原话：“其中 **E3（双端 + 困难负样本）增益最大（ΔIoU = +0.129）**”。
3. `reports/V2_Research_Conclusions.md:9`（§0 分级表）把“适配优于冻结 Qwen（R@5@0.3）”判为**稳健**
   （事件级 5 折 CV：Δ = +0.230 ± 0.060，5/5 折改善；对应 `results/phase9_reliability/cv_paired_vs_base.csv`）。
4. **seed = 1**：`experiments/make_figures_v2.py:148` 写的是
   `def predictions_table(cfg, cname="E3_dual_hard", seed=1)`，即方案自己的 `results/phase8_compare/test_predictions.csv`
   就是 E3/seed1 的输出；同时该 seed 在 E3 的三个种子里 R@5@0.5 最高（0.4333，`V2_Comparison.md:60`）。
5. **为什么不用 E6（E3 + 局部框搜索）**：E6 的主表 R@5@0.5 = 0.511（`V2_Comparison.md:19`）更好，但它是
   推理期对 top-3 框做 45 组 shift/scale 的搜索（`experiments/phase8_boxsearch.py`），
   已不属于“冻结候选窗打分”，且 `test_predictions.csv` 的复现目标是 E3。本交付统一在**同一候选窗表**上做 top-5，
   因此选 E3（见 §7 风险第 3 条）。
6. **不选 E5（+几何正则）**：`reports/V2_Research_Conclusions.md:38`（Q5）：“**没有**（独立增益）……
   CV 上 R@5@0.5 变化为负（-0.015）”；E5 的 FPR 也最差（0.325）。

## 2. 权重文件与 sha256

| 文件 | 大小 | SHA256 |
|---|---|---|
| `results\phase3_training\E3_dual_hard_seed1.pt`（**本方案主权重**） | 8,416,490 B | `63770F793709BA6A9FA93DB644ABF380038E776F2A84103DEBFDEAE84D53274E` |
| `results\phase3_training\E3_dual_hard_seed0.pt` | 8,416,490 B | `EEEFFBF02C5402463EB224612201A3E9ED9B8941E26C7391508E3AF077F4C5DB` |
| `results\phase3_training\E3_dual_hard_seed2.pt` | 8,416,490 B | `A0BAC97E36A26D8F3CDD745E9679F43E07D34061463728891B62EC21A392FE8B` |

`results\phase3_training\` 里实际有 E1–E5 × seed0/1/2 共 15 个 `.pt`（每个 4.2 MB 单端 / 8.4 MB 双端），
没有 `checkpoints\` 目录，**也没有 5 折权重**。本交付因此额外**按 `outer_fold` 重训了 5 个同配置同种子的适配器**：

| 文件（本交付生成） | 训练集 | 用途 |
|---|---|---|
| `code\..\cache\v2_E3_dual_hard_seed1_outerfold{0..4}.pt` | 其余 4 个 `outer_fold` | 给对应折的图打分的 OOF 模型 |

## 3. 打分公式与代码位置

**一句话**：`score(window) = s_pos − s_neg`，其中 `h = L2(z + W2·gelu(LN(W1·z)))`（残差投影），
`t' = L2(t + W2'·gelu(LN(W1'·t)))`，`s_pos = logsumexp_i(cos(h, t'_i)/τ)`（负类同理），
`τ = exp(logit_scale) ∈ [e^-6, e^4]` 可学习；正/负文本库 = v0.1 形态文本 `T1_balanced`（24 正 / 24 负）。

- 投影器与前向：`src/models/adapter.py:37-111`（`ResidualProjector`、`CrossModalAdapter.forward/class_scores`）
- 打分包装（本交付直接调用）：`src/eval/localize.py:68-81` `adapter_scorer` → `(s_pos - s_neg)`
- 文本库：`src/v2common.py:37-47` `load_text_bank(cfg, "T1_balanced")`（读 `data/texts/text_groups_indexed.json`）
- 权重装载：`src/train/pipeline.py:229-237` `load_model`（`torch.load(..., weights_only=False)`）
- top-5：`src/eval/localize.py:113-141`（NMS IoU 0.3 → 取前 5）；本交付与 `common_io.topk_boxes`
  **在每个测试图上逐一比对过，71/71 完全一致**（`--do check` 输出 `n_images_identical_to_shared_topk=71`）。

## 4. 数值复现：`results/phase8_compare/test_predictions.csv`

复现方式：`run_geoa_v2.py --do check`，用本方案的 `load_candidates()`（82,272 窗 / 354 图）+ 自带权重，
在方案自己的 test split（30 有框 + 41 无涡旋 = 71 图）上重算 top-5，与已存 CSV 逐行对比。

| method | 行数（我/文件） | 图像 | 框完全一致 | 最大 \|Δscore\| | \|Δscore\|<1e-3 |
|---|---|---|---|---|---|
| `adapted`（= E3/seed1） | 355 / 355 | 71 / 71 | 是（max \|Δbox\| = 0.0） | 4.8e-07 | 355/355 |
| `base`（冻结原型，无适配） | 355 / 355 | 71 / 71 | 是（max \|Δbox\| = 0.0） | 9.8e-17 | 355/355 |

指标回归（同一 test split，用 `common_io.localisation_metrics`）：

| 方法 | 指标 | 我算的 | 方案 `comparison.csv` | 一致？ |
|---|---|---|---|---|
| adapted (E3/1) | Recall@1 IoU0.3 | 0.6000 | 0.6000 | ✅ |
| | Recall@5 IoU0.3 | 0.9667 | 0.9667 | ✅ |
| | Recall@5 IoU0.5 | 0.4333 | 0.4333 | ✅ |
| | mean best IoU@5 | 0.5044 | 0.5044 | ✅ |
| | Pointing@1 | 0.9000 | 0.7667 | ❌ **口径不同** |
| base (E0) | Recall@5 IoU0.3 / IoU0.5 / mean IoU | 0.6667 / 0.2667 / 0.3752 | 0.6667 / 0.2667 / 0.3752 | ✅ |
| | Pointing@1 | 0.6333 | 0.5000 | ❌ **口径不同** |

**Pointing 口径差异（不是数值错误）**：方案的 `pointing_at_k` 定义是“第 k 名框的**中心落在 GT 框内**”
（`GeoAurora-VL/src/evaluation/localization_metrics.py`），而 `common_io.localisation_metrics` 用的是
“top-k 中任一框与 GT 的 **IoU ≥ 0.1**”。为与其余 8 个方案可比，本表与 `preds\*.csv` 一律用 `common_io` 口径。

## 5. Set A 的 out-of-fold 指标（354 图，150 张有框）

方案没有 5 折权重，因此**按共享的 `AuroraAlign\data\manifests\outer_folds.csv` 重训了 5 个 E3/seed1 适配器**
（每折：训练 = 其余 4 折的全部区域，622/617/638/680/659 个区域、281–287 张图），
用折 f 的模型只给折 f 的图打分。这是方案自己在 `experiments/phase9_reliability.py` 里用过的事件级 5 折协议的等价物，
只是把划分换成统一契约用的 `outer_fold`。

| 指标（150 张有框图，OOF） | 我算的（5 折重训，`eval()` 模式） | 方案报告的口径 |
|---|---|---|
| Recall@1 IoU0.3 | **0.6267** | canonical test（30 图）0.633±0.033；事件级 CV 0.5431±0.0528 |
| Recall@5 IoU0.3 | **0.9333** | canonical test（30 图）0.956±0.019；事件级 CV 0.9231±0.0459 |
| Recall@5 IoU0.5 | **0.3200** | canonical test 0.400±0.033；事件级 CV 0.3368±0.0798 |
| Pointing@1 | **0.9133** | canonical 0.811；事件级 CV 0.6741（口径不同，见 §4） |
| mean best IoU@5 | **0.4651** | canonical 0.497±0.010；事件级 CV 0.4641±0.0196 |

逐折（Recall@5 IoU0.3 / mean IoU@5，每折 17–38 张有框图）：
折0 **1.0000**/0.4978、折1 0.9211/0.4556、折2 0.9355/0.4232、折3 0.8235/0.4391、折4 0.9231/0.4982。

**如何解释**：OOF 的 R@5@0.3（0.9333）与 mean IoU（0.4651）几乎正中方案自己的事件级 5 折 CV
（0.9231±0.0459 / 0.4641±0.0196），说明本交付的“换折重训”协议与方案的口径一致；差异来自
① 评价图数 150 vs 30（方案 canonical 只评 30 张，方差大）；② 折的划分不同（事件级 vs `outer_fold`）；
③ 只用 seed 1（方案主表是 3 seed 均值，std ≈ 0.019 / 0.010）。

## 6. Set B（8 张新图）

- 候选窗：共享 `data\setB_windows_index.csv` + `data\setB_emb.npy`（4,410 窗 / 8 图，由 `code\encode_setB.py`
  用同一个官方 `Qwen3-VL-Embedding-2B`、同一 instruction、64/110/176 + 50% 重叠协议编码，本方案不重编码）。
- 协议：契约 §3 的“5 折 checkpoint 分数平均” → 这里是 5 个 outer-fold 适配器 `s_pos−s_neg` 的**算术平均**。
- 写 `fold = -1`、`seed = 1`。8 图 × 5 行 = 40 行，全部框都在图像边界内。

## 7. 偏离、风险、未完成项（如实列出）

1. **没有 5 折权重 ⇒ 本交付重训了 5 个折模型**（同 config/seed/超参，同 `train_adapter` 代码路径）。
   因此 `preds\GeoAurora-VL-v2_A.csv` 的分数**不等于**方案发布的那一个 canonical 模型对全部 354 图的打分
   （后者对 119 张训练图是 in-sample，会被高估，故意不用）。
   *实现细节（值得记录）*：`train_adapter` 返回的模型仍是 `train()` 模式（dropout 打开），而方案的
   `load_model()` 会调用 `.eval()`。因此对“内存里刚训好的模型”直接打分是**随机**的（我第一次运行就踩到：
   R@5@0.3 0.8933 vs `eval()` 后的 0.9333）。本交付在训练后显式 `model.eval()`，
   并验证“重训”与“重新装载 5 个 `.pt`”两条路径产出的 CSV **SHA256 完全相同**（`074C366A…727A`）。
2. **候选窗表比共享表多 920 窗**：本方案自带 `data/embeddings/neg_windows_*`（144 张负图，236 窗/图），
   共享表是 230 窗/图；合计 82,272 vs 81,352。差异只出现在**无 GT 的负图**上，不影响任何指标，
   且这是方案自己的候选协议，故照用（打分与复现都基于它）。
3. **未使用 E6 局部框搜索**（R@5@0.5 0.400→0.511，`V2_Research_Conclusions.md:42`）：它是推理期的额外搜索，
   与其它 8 个方案的“固定候选窗 + NMS”协议不可比；如上层需要更紧的框，应单列 E6，不要与本文件混用。
4. **只用 seed 1**：3 seed 的离散度（canonical R@5@0.3 ±0.019、mean IoU ±0.010）没有传递到 OOF 数字上。
5. **拒检（图像级 FPR）未输出**：契约只要求框，且 FPR 需要验证集阈值；方案报告的 0.252（E3）未在本统一口径下重算。
6. **Set B 的 embedding 由共享脚本编码**（同一模型同一 instruction），不是方案目录内的编码器；
   若上层要求“每个方案自己编码”，需要重跑 `encode_setB.py` 的等价物。
7. 未复现的部分：`test_predictions.csv` 之外的中间产物（`comparison.csv` 的 FPR 列需要验证集阈值选择，
   `phase8_boxsearch`、`phase9_reliability` 需重训 5×3 个模型）——本次只做了契约要求的“逐图 top-5 数值复现”。

## 8. 复现命令

```powershell
$py='D:\success\.venv\Scripts\python.exe'; $env:PYTHONUTF8='1'
Start-Process -FilePath $py -ArgumentList 'D:\success\predict_boxes_all_schemes\code\run_geoa_v2.py','--do','all' `
  -RedirectStandardOutput D:\success\tmp\_v2all.out -RedirectStandardError D:\success\tmp\_v2all.err -NoNewWindow -Wait
# all = check（§4 复现）+ oof（5 折重训 + Set A 预测）+ setb（Set B 预测）
```

**确定性已验证**：Set A 的 `--do oof`（现训 5 个折模型）与 `--do oof --reuse-fold-models`（重新装载）
两条路径产出的 `GeoAurora-VL-v2_A.csv` SHA256 相同（`074C366A74287A395D0A2EC43AFE298B5BC3D220B07331703A09772D93F8727A`）；
Set B 两次运行同为 `1A26DE8E…651F22`。
