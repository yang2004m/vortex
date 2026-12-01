# AuroraAlign-CSDM

**Task-Aware Common–Specific Subspace Disentanglement for Vision–Language Auroral Vortex Localization**

面向极光涡旋定位的任务感知公共—特异子空间解耦跨模态方法。
独立项目 `D:\success\AuroraAlign-CSDM`；对 `AuroraAlign`、`AuroraAlign-MSP` 与 Codex 审计目录**只读**。

> 核心假设（可证伪）：冻结 Qwen 的特征中存在跨样本普遍存在的“公共方向”，
> 它们对定位/形态区分缺乏增量价值；抑制它们应改善区域—文本匹配与定位。
> 本项目的任务是**实际检验**这一假设，而不是假定其成立。

## 1. 快速开始

```powershell
$py = "D:\success\.venv\Scripts\python.exe"
cd D:\success\AuroraAlign-CSDM
& $py -m pytest tests -q
& $py run_all.py --list
& $py run_all.py
```

单阶段：`experiments\phase0_audit.py` → `encode_embeddings.py` → `phase1_spectral_analysis.py`
→ `phase2_projection_diagnostic.py` → `phase0b_baselines.py` → `phase3_mapping_pilot.py`
→ `phase4_full_cv.py --group g1|g2|g3|g4` → `phase5_mechanism_analysis.py`
→ `phase6_text_conditioned.py` → `phase7_stats.py` → `make_figures.py` → `write_reports.py`。

## 2. 目录

```
configs/          paths / data / subspace / model / training / evaluation / locked_protocol
data/             manifests, splits/fixed_outer_cv.csv, embeddings, metadata, subspaces, pair_matrices
src/subspace/     statistics, svd_initializer, shared_projector, spectral_mapping, disentanglement
src/models/       csdm (D2-D7s), image_mapping, text_mapping, adapters
src/training/     trainer, cv, scorer, specs
src/evaluation/   metrics, localize, linear_scorer, per_image
experiments/      phase0..phase7, make_figures, write_reports
checkpoints/      full/<method>/fold*_seed*.pt + json
predictions/      topk + image scores
results/          phase0..phase7, final_comparison.csv
figures/          F1-F10（PNG+PDF）
reports/          13 份报告（含 FINAL_RESEARCH_CONCLUSIONS_中文.md）
tests/            18 个数学单测 + 产物级检查
```

## 3. 锁定协议

| 项目 | 设置 |
|---|---|
| 图像/文本向量 | 冻结 Qwen3-VL-Embedding-2B，2048 维，L2；本项目重新编码并与 MSP 缓存逐区域余弦=1.000000 |
| 外层五折 | `date_group` 分组（与 AuroraAlign / SP / MSP 同一批测试图像） |
| 内层验证 | 每个外层训练集内再留出一组事件；选参/早停/拒检阈值只用内层 |
| 候选集 | 固定多尺度滑窗 81,352 个，所有方法相同 |
| 标签 | Codex 弱标签，`unverified`；不当作专家真值；AP50/mAP 拒绝计算 |
| 统计 | 逐图配对差 + `date_group` 聚类 bootstrap 2000 次 + 符号检验；3 seeds |

## 4. Phase 与产物

| Phase | 内容 | 报告 |
|---|---|---|
| 0 | 审计、编码器锁定、协议冻结、配对重建 | `phase0_audit.md` |
| 0b | D0/D1/D8/M0 基线复现（对齐 MSP） | `baseline_reproduction.md` |
| 1 | 均值方向、协方差谱、主角度、C1/C2/C3 | `spectral_analysis.md` |
| 2 | 无训练 M0–M6 + 随机/PCA 对照 | `projection_experiments.md`、`common_component_diagnostic.md` |
| 3 | D0/D2/D4/D7 单折 pilot + 数学检查 | `mapping_pilot.md` |
| 4 | D0–D8 与监督来源消融（五折 × 3 seeds） | `learned_mapping_experiments.md`、`ablation_study.md` |
| 5 | 12.1–12.5 机制实验 | `representation_collapse_audit.md` |
| 6 | 六文本条件实验 | `cross_modal_alignment.md` |
| 7 | 配对统计、四层判据、定位结果 | `statistical_analysis.md`、`localization_results.md` |
| — | 失败案例与最终中文结论 | `failure_cases.md`、`FINAL_RESEARCH_CONCLUSIONS_中文.md` |

## 5. 结果与结论

完整结果见 `reports/FINAL_RESEARCH_CONCLUSIONS_中文.md`、`results/final_comparison.csv`、
`reports/localization_results.md`。5 折 × 3 seeds 的测试折均值：

| 方法 | 参数量 | R@5@0.5 | Mean IoU@5 | FPR | 说明 |
|---|---|---|---|---|---|
| D8 非语言类别原型 | 1.05 M + 2×2048 | **0.4941** | **0.5149** | 0.264 | 最强 |
| D6 共享 + 双端残差 | 2.10 M | 0.4771 | 0.5022 | 0.310 | |
| D7s 秩一映射（同 D2 预算） | 4,096 | 0.4725 | 0.5032 | 0.257 | |
| D1 原始双端 Adapter | 2.10 M | 0.4697 | 0.5014 | 0.275 | |
| D5 共享 + 图像残差 | 1.05 M | 0.4378 | 0.4880 | 0.396 | |
| D3 可学习公共子空间 | 11.5 k | 0.4149 | 0.4721 | 0.296 | |
| D0 原始图像 Adapter | 1.05 M | 0.3802 | 0.4720 | 0.518 | |
| D2 固定公共子空间 + 谱权重 | **19** | 0.2484 | 0.3616 | 0.408 | |
| D4 公共/特异融合 | 2 | 0.2080 | 0.3561 | 0.376 | |

**核心结论（负结果）**

1. **Phase 2**：完全抑制公共方向（M1/M3/M5）把 R@5@0.5 从 0.211 打到 0.045–0.092，
   说明“公共方向”同时承载定位必需信息；软抑制 M2 的 +0.013 在噪声范围内。
2. **D2 显著差于 D0 与 D7s**（D2−D0 = −0.122，CI [−0.226, −0.026]；
   D2−D7s = −0.204，CI [−0.309, −0.101]）：固定的公共—特异分解没有优势，反而有害。
3. **让子空间可学习（D3）显著优于固定子空间**（+0.158，CI [+0.083, +0.233]），
   但仍不如普通 Adapter / 秩一映射：收益来自“自由移动的线性方向”，不是解耦结构。
4. **非语言原型 D8 仍然最强**（D2−D8 = −0.216，CI [−0.331, −0.101]），
   语言贡献的四层判据中 Layer 2/3/4 全部不成立。
5. **表示审计**：D6 的文本端 ER 25.4、正负质心余弦 −0.994（文本坍缩成类别码），
   却仍能定位——再次说明收益是“可学习类别方向”，不是文本语义。

工程修正（已在报告中披露）：D8 的 prototype 学习率网格缺陷、D3 的双线性零梯度缺陷，
均已修复并单独重跑（`runs_d8fix.csv` / `runs_d3fix.csv`），由
`experiments/apply_bugfix_overrides.py` 可复现地替换。

## 6. 诚实性声明

- 所有数字由脚本从 `results/` 生成，不手抄；
- 负结果（例如公共方向抑制破坏定位）原样保留；
- 不把文本余弦下降、二维聚类图或 Effective Rank 变化当作方法成功的证据；
- 不以单个最佳种子报告；所有结论基于 5 折 × 3 seeds 与逐图配对 CI。

## 7. 环境

`requirements.txt`：Python 3.10、torch 2.5.1+cu124、transformers 4.57.1。
GPU：NVIDIA RTX 2060 6.4 GB（编码用）；训练为轻量映射，CPU/GPU 均可。
