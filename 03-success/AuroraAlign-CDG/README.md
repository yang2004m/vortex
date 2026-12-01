# AuroraAlign-CDG

**Candidate-Conditioned Cross-Modal Differential Grounding for Auroral Vortex Localization**
面向极光涡旋定位的候选条件跨模态双重差分方法。

独立项目 `D:\success\AuroraAlign-CDG`；对 `AuroraAlign`、`AuroraAlign-MSP`、`AuroraAlign-CSDM`
与 Codex 审计目录**只读**。

> 研究问题：在保留冻结 Qwen 原始图文共享表征的条件下，候选相关视觉差分与
> 目标—干扰文本差分能否提取**真正改善区域排序**的判别信息？
> 本项目直接检验该问题，并保留负结果。

## 1. 快速开始

```powershell
$py = "D:\success\.venv\Scripts\python.exe"
cd D:\success\AuroraAlign-CDG
& $py -m pytest tests -q
& $py run_all.py --list
& $py run_all.py
```

## 2. 目录

```
configs/      paths / data / pairing / differential / model / training / evaluation / locked_protocol
data/         manifests, splits, text_pairs, pair_matrices, proposal_metadata, embedding_cache
src/reference/    fixed_reference, local_reference, robust_reference, reference_diagnostics
src/text/         text_pair_builder, semantic_contrast
src/models/       frozen_qwen, differential_scorer, low_rank_metric, score_fusion, box_refinement
src/losses/       region_ranking, contrastive, metric_regularization, box_loss
src/evaluation/   metrics, localize, per_image
src/training/     baselines (E1/E2/E3)
experiments/      phase0, phase0b, phase1, phase2, phase3, phase7, write_reports
checkpoints/ predictions/ figures/ results/ reports/ logs/ tests/
```

## 3. 协议（锁定）

| 项目 | 值 |
|---|---|
| 编码器 | Qwen3-VL-Embedding-2B，2048 维，冻结；同一指令/像素预算 |
| 数据 | 354 区域（150 人工框正例 / 204 图像级负例）、112 条文本、39,648 条相容性 |
| 候选 | 固定多尺度窗口 81,352 个，所有方法相同 |
| 外层五折 | `date_group` 分组，与 AuroraAlign / MSP / CSDM 同一测试图像 |
| 阈值 | 内层验证 F1；测试折不参与参考/文本/参数/阈值选择 |
| 指标 | R@5@IoU≥0.5（主）、Mean Best IoU@5、FPR、R@K@IoU 0.3/0.75、Oracle |
| 统计 | 逐图配对差 + `date_group` cluster bootstrap |

## 4. 执行状态

| Phase | 内容 | 状态 |
|---|---|---|
| 0 | 数据/泄漏审计、协议冻结、文本对比对 | 见 `reports/phase0_data_audit.md` |
| 0b | E0–E3 基线复现 | 见 `reports/baseline_reproduction.md` |
| 1 | 全候选 Oracle、Top-K 误差、A/B 失败分类 | 见 `reports/oracle_analysis.md` |
| 2 | R0–R4 × T0–T4 冻结差分诊断 | 见 `reports/frozen_differential_diagnostic.md` |
| 3 | 参考污染与 gate 消融 | 见 `reports/reference_reliability_analysis.md` |
| 7 | 机制验证 | 见 `reports/mechanism_analysis.md` |
| 4/5 | 低秩度量与完整 CV | **未执行**：Gate 2 未通过（见 `reports/statistical_analysis.md`）；实现与数值检查已完成 |
| 6 | 框精化 | **未执行**：Phase 1 显示 B 类（排序）为主、A 类约 12%；代码已实现 |

## 5. 主要结果

| 条件 | R@5@0.5 | 说明 |
|---|---|---|
| E0 冻结 Qwen | 0.2109 | 与 CSDM M0 逐位一致 |
| E3 训练类别原型 | 0.4635 | 最强基线 |
| T4 非语言原型方向（无参考） | 0.4476 | 无需训练 |
| T2 审计文本对比（R0） | 0.1780 | 低于随机文本对 T3 = 0.2772 |
| R2/T2 双重差分 | 0.1873 | 相对 R0/T2 无增益 |
| R2/T4（候选相关 + 原型） | 0.4007 | 同一 T4 下低于 R0/R1/R4 |
| R2/T4 vs R0/T4 | Δ = −0.0436 | 95% CI [−0.0669, −0.0209]：候选相关参考显著更差 |

**Gate 2 未通过**：T2 文本对比不如随机文本对，候选相关参考在同一文本下不如固定/随机参考；
收益只能归于“非语言类别方向”，不是双重差分。按任务书停止规则不进入 Phase 4/5。

## 6. 诚实性声明

- 所有数字由脚本从 `results/` 生成；不虚构性能；
- Codex 形态/相容性标签为弱标注，所有语义指标只称“弱标签一致性”；
- 不计算 mAP/AP50（实例标注不完整）；
- 若 Gate 2 未通过，不进入复杂度量学习，也不会把分数变化包装成定位收益。

## 6. 环境

Python 3.10、torch 2.5.1+cu124、transformers 4.57.1；GPU RTX 2060（编码）；
基线训练为轻量 MLP，CPU/GPU 均可。
