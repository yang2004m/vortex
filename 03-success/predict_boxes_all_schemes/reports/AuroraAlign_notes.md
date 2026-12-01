# AuroraAlign — 统一预测框导出说明（notes）

契约：`D:\success\predict_boxes_all_schemes\CONTRACT.md`
方案目录：`D:\success\AuroraAlign`（scheme id 字符串 `AuroraAlign`）
执行脚本：`D:\success\predict_boxes_all_schemes\code\run_auroralign.py`
输出：`preds\AuroraAlign_A.csv`（354 图 × 5 框）、`preds\AuroraAlign_B.csv`（8 图 × 5 框）

---

## 1. 选定的方法配置：`phase8` / `A6`

`A6 = DualAdapter(adapter="dual", codes="T0", hard_neg="hard", preserve=0.1, consistency=0.5)`
（定义见 `AuroraAlign/Reproducible_Code/src/specs.py` 第 73 行 `_s("A6", ...)`；
checkpoint 内 `spec` 字段与之一致：`{"name":"A6","adapter":"dual","codes":"T0","hard_neg":"hard",
"preserve":0.1,"consistency":0.5,"hidden":256,"dropout":0.1}`）

**为什么是 A6（引用方案自己的最终报告）**

- `reports/Research_Conclusions.md` §1「关键数字」表（第 33 行）把最终方法直接命名为
  **`| AuroraAlign (A6) | 0.387 | 0.920 |`**（列头为 R@5@0.5 / R@5@0.3）。
  §0.1 头条发现 #1（第 19 行）叙述「任何适配器都在 0.47–0.49 左右」，即该表就是方案的最终交付模型。
- `reports/Failure_Analysis.md` 第 3 行写明失败案例的来源是
  **「`A6 (AuroraAlign 完整方法), fold 0, seed 0`」**——"完整方法" = A6。
- `reports/Ablation_Study.md` 第 13 行 A6 行：R@5@0.3 0.920 / R@5@0.5 0.387 / Mean IoU@5 0.472 / FPR 0.231；
  A0–B5 全表里 A6 的 **FPR 最低（0.231）**，即在 15 run 平均下拒检最好、定位几乎不掉的那一支。

**与「逐级增量」判断规则的关系（诚实说明）**
`Ablation_Study.md` §判断规则（第 43–48 行）要求模块在两个指标上有正增益、≥4/5 折方向一致才保留。
按该规则，`A3→A4`（困难负样本）Δ = −0.002、`A4→A5`（表示保持）Δ = −0.025 都**不满足**，
严格照此推导最终架构应是 **A3**；`A5→A6`（一致性）Δ = +0.006 为正。
方案自己在最终结论里仍把 **A6** 作为"AuroraAlign 完整方法"（`Failure_Analysis.md`、`Research_Conclusions.md`
§1），因此本任务按父任务要求"按方案自己的最终报告选主方法"取 **A6**，而不是取 R@5@0.5 略高的 B0（随机原型，
0.430）/A4（0.406）。这一点已作为 caveat 上报。

模型参数（方案 `AuroraAlign_Method.md` §4）：可训练 2,102,787 = 图像适配器 1,051,393 + 文本适配器 1,051,393 + 温度 1，
冻结主干 Qwen3-VL-Embedding-2B ≈ 2 B。纯 CPU 推理，`torch.set_num_threads(4)`，未使用 GPU。

## 2. checkpoint 文件 + sha256

`D:\success\AuroraAlign\checkpoints\phase8\A6_f<fold>_s<seed>.pt`（15 个，各 8,416,700 B）

| 文件 | sha256 |
|---|---|
| A6_f0_s0.pt | 6c261f8e9966bc66f3c17c280982e2961a674642663217c235545a46f1120eec |
| A6_f0_s1.pt | d3db83e59754d9320f16c93c08a93997d676193558db69d967e4d88a06120aa2 |
| A6_f0_s2.pt | 3cbcd0434b3059891c3bd8fe095ab6eec7c8a56de3ab70954ba7a627545df2a2 |
| A6_f1_s0.pt | 0d3df28f2ab94d6d4b4770bbe5aa8ebd0ef02a7642ecf3acb2363ec298403367 |
| A6_f1_s1.pt | 314d49d4938c748c19e62ad3d147376f43c30dc31007830a2a25bd33d67a97aa |
| A6_f1_s2.pt | 4f601ff642fafa52ac2e3319348bfad7d3db6c7e31ea820bdfa67d8b4e0ca6ab |
| A6_f2_s0.pt | 522148fab775863d3d58f796eafc5db31844e6f538232afb3d3c1dd2966eded3 |
| A6_f2_s1.pt | 842f44ce28ec9ce3fe5b3a88908eb634d7723f12ce31ebc4c8793f5e2803652c |
| A6_f2_s2.pt | f599f390d8cf5875106cd76a6853894410f0ad6d1717f3ee23954a4b02de3cc0 |
| A6_f3_s0.pt | 0c9311a6eab9d6f1065f7c2118575684f1c3287c2f6cd20c9f23d295cdc422af |
| A6_f3_s1.pt | 683dac545ad03ef24153f2831e616968bebe4b4e8cdf77c3d2804e5142652b08 |
| A6_f3_s2.pt | 41b1177c613f4d4a11ec83ce3606b5172203cc7028bd6d54a4231333ec664e50 |
| A6_f4_s0.pt | 982045af1bc8d6b53c5a9ea0adaf454500a4dce53977cd359946a7ea27d64246 |
| A6_f4_s1.pt | fab51326f1d4c1acfeaac3b24a2ad3443c955ec3795141abbdbe1404cedaddb9 |
| A6_f4_s2.pt | 334000c57c3066b7e5cc2cc041b17145445c33e2d2b9eee2cb657a4df94f9d7d |

文本码（`DataHub.codes(AlignSpec(codes="T0"))` 读到的正是这两个文件）：

| 文件 | sha256 |
|---|---|
| data/cached_embeddings/texts/T0_pos.npy (12×2048) | 319d2c890e74938ef55af47b0114d4c4927947bc5a2ddfa85b0a6e8673d2a3ad |
| data/cached_embeddings/texts/T0_neg.npy (12×2048) | 73efbe0a2309add4492fb173dba5924178bcf534c3ab9f9e59f7485ef8503193 |

## 3. 打分公式

一句话：区域分数 = 正类文本库 logsumexp 相似度 − 负类文本库 logsumexp 相似度，
即 `S(z) = logsumexp_j ⟨g_I(z), g_T(t⁺_j)⟩/τ − logsumexp_j ⟨g_I(z), g_T(t⁻_j)⟩/τ`，
其中 `g_I/g_T` 是 checkpoint 里的残差低秩适配器 `L2(z + γ·W2·GELU(LN(W1 z)))`，`τ = exp(logit_scale)`（A6 实测 2.0633 → τ ≈ 7.87）。

关键代码位置：
- `AuroraAlign/Reproducible_Code/src/models/dual_adapter.py`：`class_scores()`（第 53–58 行，logsumexp 与 τ）、`forward()`（第 60–63 行，`score = s_pos − s_neg`）。
- `AuroraAlign/Reproducible_Code/src/models/image_adapter.py` / `text_adapter.py`：残差适配器（第 29–31 / 25–27 行）。
- `AuroraAlign/Reproducible_Code/src/align_pipeline.py`：`save_predictions()`（第 416–437 行，逐图 top-5 + NMS）是本脚本输出协议的原始出处；`DataHub.codes()`（第 153–160 行）给出文本码。
- 本脚本 `predict_boxes_all_schemes/code/run_auroralign.py`：`CheckpointScorer`（重建模型，与 `experiments/regenerate_predictions.py` 第 49–70 行完全一致）、`top5_per_image()`（复用 `common_io.topk_boxes`，k=5、NMS IoU=0.3）。

候选窗与 NMS：直接用契约共享的 `common_io.load_candidates()`（81,352 行 / 354 图，small→medium→large），
与方案 `localization/patch_generator.load_candidates()` 是同一批缓存（同 `patches_*` + `neg_windows_*`），
逐图框与 embedding 一致；这一点被下面的复现结果直接证实。

## 4. 数值复现结果（硬性检查）

对方案自己保存的 **全部 15 个逐图预测文件** `results/phase8/predictions/A6_f<f>_s<s>.csv` 做回归：

| 项目 | 结果 |
|---|---|
| 对比 checkpoint 数 | 15（5 折 × 3 seed） |
| 对比 image_id 数 | 1,062（A6 各文件图数 68/73/73/73/67 × 3 seed） |
| top-5 框完全一致（IoU = 1.0，坐标差 < 1e-6） | **1,062 / 1,062 = 100%** |
| 最大分数差 `max |Δscore|` | **4.77e-07**（float32 误差量级） |
| 不一致条目 | 0 |

即本脚本重建的模型 + 共享候选窗，与方案内部 `save_predictions()` 的输出**逐框、逐分数一致**。

## 5. Set A OOF 指标（354 图，含 GT 的 150 图）

三个口径都列出，避免混淆：

| 口径 | R@1@IoU0.3 | R@5@IoU0.3 | R@5@IoU0.5 | mean_best_IoU@5 | 说明 |
|---|---|---|---|---|---|
| 方案报告（`Research_Conclusions.md` §1 / `Ablation_Study.md` A6 行） | — | **0.920** | **0.387** | **0.472** | 15 run 的平均 |
| 本脚本按**同一 per-run 协议**复算（15 个 (fold,seed) 分别算再平均） | 0.5572 | **0.9197** | **0.3874** | **0.4718** | Δ = −0.0003 / +0.0004 / −0.0002 |
| 本脚本**实际交付**的预测（fold 内 3 seed 分数平均，pooled over 354 图） | 0.5867 | 0.9333 | 0.3933 | 0.4752 | 交付口径，见 §7 |
| 同上（按折 macro 平均） | 0.5705 | 0.9296 | 0.3913 | 0.4737 | |
| 仅 seed 0（单 checkpoint，pooled） | 0.5800 | 0.9067 | 0.3867 | 0.4706 | 参考 |

结论：报告值在**逐 run 口径下被精确复现（误差 ≤ 0.0004，远优于契约的 ±0.01）**；
交付的 seed 平均预测比单 run 略好（R@5@0.3 +0.014），这是分数平均降噪的效果，不是复现误差
（两种口径的 top-5 框来自同一批 checkpoint，见 §4）。其他参考：pointing@5 = 0.9933；
图级 top-1 分数均值 0.145（150 张有 GT 图 0.162 vs 204 张负图 0.133），
即分数本身对"有无涡旋"的可分性不强——与方案报告里 A6 的 FPR 0.231（并非 0）的拒检水平一致。

## 6. Set B（新图）

- 状态：**已完成**。用共享缓存 `data/setB_windows_index.csv` + `data/setB_emb.npy`（8 图 / 4,410 窗）。
- 协议：**15 个 checkpoint（5 折 × 3 seed）的分数平均** —— `np.mean([scorer_i(z) ...], axis=0)`，
  与契约 §3 的「5 个 fold checkpoint 分数平均」一致（我额外把每折的 3 个 seed 也平均，与 Set A 口径统一）；
  CSV 中 `fold = -1`、`seed = -1`。
- 逐图窗口数（图尺寸不同，故窗数不同）：B01/B02/B03/B04 = 234、B05/B06 = 331、B07/B08 = 1,406。
- Set B 图没有 GT，故不出指标；top-1 分数 0.040–0.169。

## 7. 偏离、风险、未完成项

1. **seed 口径（唯一实质偏离）**：契约只规定 Set A 按 outer_fold 用对应 fold 的 checkpoint。方案每个 (fold, seed) 都是一个独立模型，
   报告数字是 15 run 的平均。交付文件对**同一折的 3 个 seed 做了分数平均**（`seed = -1` 表示 seed 平均），
   以便 (a) 与 Set B 的 checkpoint 平均协议统一、(b) 与报告口径更接近。若上层需要"单一模型"口径，
   改 `run_auroralign.py` 的 `SEEDS = (0,)` 重跑即可（约 20 s，得 R@5@0.3 = 0.9067）。
2. **A6 vs A3 的选择有内部张力**：`Ablation_Study.md` 的模块判定规则严格推导会得到 A3（困难负样本、表示保持的 Δ 为负），
   但方案最终报告把 A6 命名为"AuroraAlign 完整方法"。已按"以最终报告为准"取 A6，见 §1。
3. **`ckpt["proto"]` 未使用**：A6 的 `codes="T0"`，不是 `learnable`，所以 `proto` 与方案自己的
   `regenerate_predictions.py` 一样被忽略（该脚本只在 `codes == "learnable"` 时加载 proto）。A6 的 `proto` 字段为空/不参与。
4. **文本码读取路径**：脚本没有实例化完整 `DataHub`（会再加载 ~0.7 GB 候选表），而是用 `CodesHub(DataHub)`
   只继承其 `_load_texts()` / `codes()`（`align_pipeline.py` 第 125–131、153–160 行），读的就是同一批
   `data/cached_embeddings/texts/T0_{pos,neg}.npy`（sha256 见 §2），所以码向量与训练时逐位相同。
5. **候选窗顺序**：使用 `common_io.load_candidates()`（全局按 patch_id 去重）而非方案内部按 scale 去重，
   两者行集相同；复现结果 1,062/1,062 逐框一致即证明顺序差异不影响任何输出。
6. 未做：`phase5` 的 TCBR 框精化（`B4/B5`）没有接入。方案自己的结论是文本条件精化 ΔIoU = +0.000、
   且"纯几何最强"，`Ablation_Study.md` 也把 B4/B5 标注为"精化后、不与 R@5@0.3 对应"，
   故不进入主方法；另外 `checkpoints/` 下**没有 phase5 目录**（该阶段的回归头没有随代码发布），
   因此即使想接也无法在本环境重建，本任务未产出精化框版本。
7. 运行环境：`D:\success\.venv\Scripts\python.exe`，CPU（`torch.set_num_threads(4)`），全程无 GPU；
   Set A 约 15 s、Set B 约 10 s（不含候选表加载）。
