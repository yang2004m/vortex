# 基线复现（Gate 0 的一部分）

用**旧项目的 12+12 文本库**（`AuroraAlign/data/cached_embeddings/texts/T0_pos.npy` / `T0_neg.npy`）与本项目的候选窗口、五折、指标代码，冻结 Qwen 打分，重现旧报告的 frozen-T0 基线。评分约定沿用旧代码（logsumexp 不除温度）。

| 指标 | 旧报告（AuroraAlign） | 本项目复现 | 判定 |
|---|---|---|---|
| recall@5_iou0.3 | 0.4978 | 0.4978 | 一致 |
| recall@5_iou0.5 | 0.1320 | 0.1320 | 一致 |
| mean_best_iou@5 | 0.3032 | 0.3032 | 一致 |
| pointing@1 | 0.2388 | 0.2388 | 一致 |

结论：**候选集、五折划分、GT 框与指标实现完全可复现**（逐位一致）。

两处差异及其原因：

- **FPR**：旧代码在**被评价的划分本身**上选择阈值（测试集自选），本项目改为在**内层验证事件**上选择，因此 FPR 数值不同；这是修正，不是不可复现；
- **Region AUC**：旧基线使用旧的随机负裁剪（`neg_crop_random`），本项目使用 Codex 生成的 158×158 负来源区域裁剪，负样本集不同，因此区域 AUC 不可直接比较。

复现脚本：`experiments/reproduce_baseline.py`；结果：`results/phase3/reproduction_old_bank_summary.json`。