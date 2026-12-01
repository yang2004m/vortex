# AuroraAlign-SP — 预测框复现记录（Set A / Set B）

> 生成代码：`code/run_sp.py`（本次运行日志 `tmp/_sp.out`，结构化校验 `reports/_sp_run.json`）。
> 遵循 CONTRACT §1：`Start-Process` + `D:\success\.venv\Scripts\python.exe`，纯 CPU，
> `torch.set_num_threads(4)`；未连接/下载任何远程权重，未使用 GPU。

## 0. 一句话结论

- **SP 从未保存过任何训练好的模型**：`AuroraAlign-SP/checkpoints/` 为空，整个目录树没有
  `*.pt/*.pth/*.npz`；`src/sp/pipeline.py::train_fold` 训练完直接返回内存对象，不落盘
  （`configs/sp.yaml` 的 `out_checkpoints` 从未被写入）。
- SP 是在 **base AuroraAlign** 上做的诊断研究（`src/sp/pipeline.py` L37–40 直接复用 base 的
  `DataHub` / `evaluate_fold`），其最终定位模型 `B3_dual` 的配方与 base 的 `P2_dual` 完全相同。
  因此按任务允许的替代关系，用 **base `AuroraAlign/checkpoints/phase2/P2_dual_f{fold}_s{seed}.pt`** 推理；
  该替代关系在 §1/§7 明确标注。
- 复现验证很强：本脚本对 base 自存的 10 个 `P2_dual` 逐检查点预测（708 张图 × 5 框）**708/708 完全一致**，
  max\|Δscore\| = `4.8e-07`；用同一 estimator 算出的 R@5@IoU0.3 = **0.9263**，与 SP 报告的
  `B3_dual` **0.9266** 只差 0.0003。
- Set A / Set B 均已产出（Set B 用 5 折 × 2 seed 共 10 个检查点平均）。

## 1. 选定配置与替代关系

| 项 | 值 |
|---|---|
| SP 自己的最终配置 | `B3_dual`：`Spec(adapter="dual", codes="T0", epochs=120, hidden=256, dropout=0.1)` |
| SP 的 TSRP 选择 | 5 折全部 `variant=combined, lam=0.0` → 关系损失关闭 → 等价于 `B3_dual` |
| seed | 0, 1（SP Phase 1 的 2-seed 协议） |
| 本次实际权重 | base `AuroraAlign` 的 `P2_dual`（同一 `DualAdapter` + T0 文本库 + 同一 `align_loss`） |

依据（原话位置）：

- `AuroraAlign-SP/README.md` L8–9：“本仓库是 `D:\success\AuroraAlign` 的后续研究线（SP = semantic preserving）”，
  L11–12：“上一轮已证明：轻量适配器显著改善粗定位，但训练后文本库全维坍缩……本轮目标：先把坍缩定量审计清楚……”。
- `src/sp/pipeline.py` L37–40：`from align_pipeline import DataHub, evaluate_fold`（直接用 base 的数据/评估）。
- `experiments/phase1_baselines.py` L47：`"B3_dual": Spec(name="B3_dual", adapter="dual", codes="T0")`；
  L48：`"B4_dual_pres": ... lam_pres=0.1`（消融项，不是最终选择）。
- `results/phase2/selected.csv`：5 折都是 `combined, 0.0` → TSRP 关系损失在最终选型里没有生效。
- `reports/Research_Conclusions.md` L26–30：“若 Gate B 与 C 均不通过，本阶段结论是：语义保持可以在结构上做到，
  但没有转化为文本条件定位能力” —— SP 是诊断研究，不是新定位模型。
- `reports/Adapter_Baseline_Comparison.md` 表：`B3_dual` R@5@0.3 0.927 / R@5@0.5 0.411 / Mean IoU 0.480。

**为什么替代成立**：SP 的 `B3_dual` 就是 base `P2_dual` 的配方（`DualAdapter` 双端、T0 科学文本、
`align_loss`、120 epoch、内层验证早停）。base 的 `P2_dual` 是 5 折 × 3 seed 全部落盘的同一模型，
因此它是“SP 会训练出的那个模型”唯一可用的持久化版本。§4 用数字证明两者在 IoU0.3 上一致。

## 2. checkpoint 与 sha256（本次实际使用）

`AuroraAlign-SP/checkpoints/` 为空；以下是 base `AuroraAlign/checkpoints/phase2/` 的 `P2_dual`：

| 文件 | sha256 |
|---|---|
| `P2_dual_f0_s0.pt` | `01ef02d040733c4624a0d22ca94d774ba0de240afbb9a0cb68b97bb5b78f6df1` |
| `P2_dual_f0_s1.pt` | `5d32e18972bea4abf03b26fd901314ca676c43e0b5e094464917a028b6875b27` |
| `P2_dual_f1_s0.pt` | `be5651e5bea59defba990b977acf152d4036c2f78f96e693d42be464bcb184df` |
| `P2_dual_f1_s1.pt` | `9c0d0e1363014ce61c0db4806361778805b5d3ba2eec9179dcfbec02f65633b7` |
| `P2_dual_f2_s0.pt` | `60c9951bff5e11052ea12dfcb9ae7bab81c2da4e25b75720d0858dbb8389ab7e` |
| `P2_dual_f2_s1.pt` | `6290f1c36874e819aed5503a5169e6174d69ff117718614f28040ab59f213ebb` |
| `P2_dual_f3_s0.pt` | `292d41d9698a14bdf5f7cacf7d6c096e9e18db3b6af08c410ae95605bb5e84d4` |
| `P2_dual_f3_s1.pt` | `98eba3be22204a612832913ca362b509889bb6067fb0b3f8817fbe7c03420194` |
| `P2_dual_f4_s0.pt` | `64525287cb1985575568478ce10e9d739cd528976fbfe88b2d35a21d4afd72ed` |
| `P2_dual_f4_s1.pt` | `73b7318470d1569b450c16693b1a7c5cb38ee0a4e4229c58d222ebf3e0452f17` |

## 3. 打分公式与代码位置

```
S(z) = logsumexp_j < g_I(z), g_T(t+_j) > / τ
     - logsumexp_j < g_I(z), g_T(t-_j) > / τ ,      τ = exp(logit_scale)
```

- `g_I` / `g_T` = 图像侧 / 文本侧 residual low-rank adapter，`t+_j` / `t-_j` = T0 文本库的
  12 条正类 / 12 条负类描述。
- 实现：`AuroraAlign/Reproducible_Code/src/models/dual_adapter.py` L53–63（`class_scores` / `forward`），
  与 `experiments/regenerate_predictions.py` L49–70 的重建方式一致。
- 本脚本：`run_sp.py` 的 `CheckpointScorer`（L88–120）按检查点重建 `DualAdapter` 并打分，
  然后 `topk_boxes(k=5, iou=0.3)`（与所有方案一致的 NMS）。

## 4. 数值复现结果

| 检查 | 结果 |
|---|---|
| 逐检查点预测 vs base 自存 `P2_dual_f{f}_s{s}.csv` | **708/708** 张图的 top-5 框完全一致（10 个检查点 × 约 71 图），max\|Δscore\| = **4.77e-07**，失败 0 |
| 同一 estimator 的 R@5@0.3 | 本脚本 **0.9263** vs base `phase2/runs.csv` 的 `P2_dual`(seed0/1) **0.9263**（逐位一致） |
| 同一 estimator 的 R@5@0.5 | 本脚本 **0.3833** vs base 同两 seed **0.3833** |
| 同一 estimator 的 MeanBestIoU@5 | 本脚本 **0.4747** vs base **0.4747** |
| 同一 estimator 的 Pointing@1 | 本脚本 **0.7418** vs base **0.7418** |

与 SP 自己报告的 `B3_dual`（`results/phase1/summary.csv`，5 折 × 2 seed 的 run 平均）：

| 指标 | 替代模型（同 estimator） | SP 报告 B3_dual | Δ |
|---|---|---|---|
| recall@5_iou0.3 | **0.9263** | **0.9266** | **+0.0003** |
| recall@5_iou0.5 | 0.3833 | 0.4113 | −0.0280 |
| mean_best_iou@5 | 0.4747 | 0.4802 | −0.0055 |
| pointing@1 | 0.7418 | 0.7005 | +0.0413 |

IoU0.3 完全吻合；IoU0.5 的 0.028 差距来自**不同训练运行在严格阈值上的种子方差**，不是协议差异：
base `P2_dual` 三个 seed 的 R@5@0.5 分别是 0.4112 / 0.3554 / 0.4583（3-seed 均值 0.4083 ≈ SP 的 0.4113），
而 SP 协议只用 seed 0/1 → 0.3833。IoU0.3 在三 seed 上是 0.9296 / 0.9231 / 0.9413，稳定得多。

## 5. Set A OOF 指标（CONTRACT 定义：150 张有 GT 图，IoU 0.3）

| 条件 | recall@1_iou0.3 | recall@5_iou0.3 | mean_best_iou@5 | （参考）recall@5_iou0.5 |
|---|---|---|---|---|
| **交付 CSV（seed 0+1 分数平均，pooled 150 图）** | **0.6733** | **0.9400** | **0.4898** | 0.4333 |
| 交付 CSV 的五折 macro | 0.6604 | 0.9360 | 0.4854 | 0.4229 |
| 只用 seed 0（pooled，参考） | 0.6267 | 0.9333 | 0.4856 | 0.4133 |
| run 平均 estimator（= SP 报告协议，见 §4） | 0.6009 | 0.9263 | 0.4747 | 0.3833 |

说明：SP 报告的 0.9266 是“先按 run 算指标、再平均”，而交付 CSV 是“先把 seed 0/1 分数平均、再算指标”，
后者相当于 2 模型集成，指标自然高约 0.014（0.9400 vs 0.9263）。**同 estimator（run 平均）与 SP 报告差 0.0003**，
说明模型、候选、NMS、GT 都对齐。

## 6. Set B

- 文件：`preds/AuroraAlign-SP_B.csv`，8 张图 × 5 行 = 40 行，`fold=-1`，`seed=-1`。
- 协议：5 折 × 2 seed 共 **10 个检查点**的分数平均（`np.mean`），再按每图 NMS(0.3) top-5。
- 8 张新图无 GT，未计算指标。

## 7. 缺什么、偏离与风险（诚实性说明，CONTRACT §5.3）

**SP 自己没有任何可复现的权重**

1. `AuroraAlign-SP/checkpoints/` 目录为空；全树 `Get-ChildItem -Include *.pt,*.pth,*.npz` 结果为空。
2. `src/sp/pipeline.py::train_fold`（L119–224）训练后只 `return model, bank, tp, tn, hist`，从不 `torch.save`；
   `configs/sp.yaml` 的 `out_checkpoints` 在 `experiments/` 中没有任何写入点。
3. `results/phase0/checkpoint_inventory.csv`（495 行）列出的全部是 **base 项目** 路径
   （`phase1/...`、`phase2/P2_dual...`、`phase3/P3_hard...`），即 Phase 0 审计读的是 base 权重。
4. `results/phase1_runs` 的 70 行是 7 个配置 × 5 折 × 2 seed 的训练记录，但没有对应权重文件。

**替代关系（必须在所有下游结论里保留）**

- 交付的 SP 预测**不是** SP 自己训练出的 `B3_dual`，而是 base `P2_dual`（同配方、不同训练运行）。
  两者在 R@5@IoU0.3 上差 0.0003、MeanBestIoU 差 0.0055，可视为同一方法的两次实现。
- SP 的 TSRP（λ>0 的关系损失）**没有体现**，因为 SP 自己的 5 折选型全部是 λ=0；
  若上层要展示 TSRP 的定位效果，需要 SP 重新训练并保存权重，本机没有这些权重。
- SP 的 Phase 3 文本条件定位结果（`results/phase3/text_conditioned_localization.csv`）是
  prompt 级别的 `gt_max_iou` 诊断，不含逐图 top-5 框，无法作为逐框图回归基准；因此本方案的逐图回归
  用的是 base `P2_dual` 的 10 个 prediction CSV（同上，已标注替代）。

**风险 / 未完成项**

- 未重训 SP 模型（CPU 上 120 epoch × 5 折 × 多个配置不现实；且重训会得到与 SP 报告不同的随机运行）。
- SP 的 `B4_dual_pres`（R@5@0.3 0.944）在 SP 报告里更高，但它是消融项、不是 SP 的最终选择
  （`results/phase2/selected.csv` 选的是 `combined, λ=0`），故未采用；如需“SP 最好定位”可改用
  `P2_dual_preserve` 权重，但那就偏离了 SP 的最终选型。
- 交付 CSV 的 `seed=-1` 表示 2-seed 分数平均；单 seed 的数值已在 §5 给出。
