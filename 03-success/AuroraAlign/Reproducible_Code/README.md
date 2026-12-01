# AuroraAlign

**Data-Efficient Local Vision-Language Alignment for Auroral Vortex Localization in All-Sky Images**

冻结 Qwen3-VL-Embedding-2B，只训练轻量局部适配器（1.0–2.1 M 参数）与一个微型框回归头，
把"ASI 图像局部区域 ↔ 极光形态科学描述"的对齐在嵌入空间中做小幅修正，
用于涡旋极光的**框定位 + 置信分数 + 形态描述 + 无涡旋拒检**。

> 本项目的核心不是再提高几个点，而是用受控实验回答四个问题：
> ① 科学形态文本真的有用吗（T0 vs T1/T2/T3/T3b/T4/T5）？
> ② 跨模态适配是否只是"有监督的视觉分类器"？
> ③ 困难负样本能否改善拒检而不牺牲召回？
> ④ 文本条件能否改善**框**的精度？
> 如果答案是否定的，报告会直接写"否"，并给出最小修改方案。

---

## 1. 快速开始

```powershell
$env:PYTHONPATH = "D:\success\AuroraAlign\src;D:\success\GeoAurora-VL-v2\src"
cd D:\success\AuroraAlign

& D:\success\.venv\Scripts\python.exe -m pytest tests -q          # 12 个单测
& D:\success\.venv\Scripts\python.exe experiments\run_all.py --list
& D:\success\.venv\Scripts\python.exe experiments\run_all.py        # 断点续跑
```

单阶段：

```powershell
& D:\success\.venv\Scripts\python.exe experiments\phase0_audit.py
& D:\success\.venv\Scripts\python.exe experiments\phase1_text_ablation.py
```

## 2. 目录

```
configs/                data.yaml  model.yaml  training.yaml  evaluation.yaml
data/
  manifests/            outer_folds.csv  inner_validation_splits.csv  sample_manifest.csv
  texts/                text_banks.json/csv（T0–T3b）、counterfactual_pairs.csv、rephrasings.csv
  splits/               （预留）
  cached_embeddings/    文本编码、增强视图、负样本窗口、窗口像素统计
src/
  core.py               路径/配置/日志/清单
  align_pipeline.py     训练与评价主流程（每折独立）
  specs.py              所有实验配置的唯一来源
  encoders/             qwen_embedding（复用 v2 封装）、encode_texts.py
  models/               image_adapter / text_adapter / dual_adapter / prototype_head /
                        text_conditioned_refiner（回归头定义在 phase5 脚本内）
  losses/               contrastive / ranking / preservation / consistency / bbox_loss
  mining/               hard_negatives.py（只在训练折内挖掘）
  localization/         patch_generator / candidate_scoring / postprocess
  evaluation/           region_metrics / localization_metrics / detection_metrics /
                        calibration / bootstrap
  visualization/        paper_figures.py（Figure 1–10）
experiments/            phase0…phase9、_sweep.py、regenerate_predictions.py、
                        write_reports.py、run_all.py
results/                每阶段的 runs.csv + predictions/ + summaries
checkpoints/            每 (config, fold, seed) 的模型权重
figures/Paper_Figures/  Fig1–Fig10 + Fig11–Fig13（文本相似度/文本分支容量，补充图）（PNG 300dpi + PDF）
reports/                10 份报告
Reproducible_Code/      代码、配置、脚本、依赖快照
```

## 3. 协议要点（不可违反）

| 约束 | 实现 |
|---|---|
| 不新增外部数据 | 只用 150 框 + 204 非涡旋整图 + 已缓存 embedding |
| 不重训主干 | Qwen3-VL-Embedding-2B 全程冻结 |
| 不用测试集选择 | 早停、阈值、超参全部用外层训练折内的**内层验证事件** |
| 事件级划分 | 按 `date_group` 分组；同图所有候选/增强共享同一折 |
| 不使用真实框选候选 | 测试时只用图像自身产生的固定多尺度候选 |
| 必须报告失败 | `Failure_Analysis.md` + Fig9 固定保留失败案例 |
| 不可计算就不给数 | AP50 由评价代码主动拒绝（`annotation_complete` 未知） |

统计单位是**观测日期组**，不是 patch；每折正样本 17–38 张，R@5 的分辨率约 0.03–0.06。

## 4. 实验阶段

| 阶段 | 内容 | 主要产物 |
|---|---|---|
| Phase 0 | 数据审计、折划分、样本清单 | `Baseline_Audit.md`, `data/manifests/*` |
| Phase 1 | **SSCB**：T0–T5 文本语义贡献 + 反事实 | `Scientific_Text_Contribution.md` |
| Phase 1b | 文本—文本相似度结构（库是否坍缩） | `results/phase1b/`, Fig11 |
| Phase 1c | 120 条描述统一相似度矩阵 + 文本分支容量 | `results/phase1c/`, Fig12/13 |
| Phase 1d | 去坍缩码（resid/centered/wdiff）对照 | `results/phase1d/` |
| Phase 2 | DELCA：图像端/文本端/双端/视觉分类器 | `Local_Alignment_Report.md` |
| Phase 3 | CHND：困难负样本与拒检 | `Hard_Negative_Report.md` |
| Phase 4 | CSLC：多视图一致性 | `Ablation_Study.md`（含 P4 行） |
| Phase 5 | TCBR：文本条件框精化 | `Text_Conditioned_Refinement.md` |
| Phase 6 | DEB：训练事件比例曲线 | `Data_Efficiency_Report.md` |
| Phase 7 | 位置/亮度/结构鲁棒性 | Fig10 |
| Phase 8 | A0–B5 完整消融 | `Ablation_Study.md` |
| Phase 9 | 事件级配对统计 | `results/phase9/contrasts.csv` |
| 汇总 | 结论与可行性 | `Research_Conclusions.md` |

## 5. 报告索引

`AuroraAlign_Method.md`、`Baseline_Audit.md`、`Scientific_Text_Contribution.md`、
`Local_Alignment_Report.md`、`Hard_Negative_Report.md`、`Text_Conditioned_Refinement.md`、
`Data_Efficiency_Report.md`、`Ablation_Study.md`、`Failure_Analysis.md`、
`Research_Conclusions.md`，以及 `figures/Paper_Figures/`。

## 6. 诚实性声明

- 所有报告中的数字由 `experiments/write_reports.py` 从 `results/**/*.csv` 生成，不手抄；
- 每个 Gate 的判定由数据计算（折级配对 + 符号检验），并明确写出"不成立"的情形；
- 负结果（例如科学文本未优于极简文本、几何正则无效、视觉分类器不弱于跨模态）
  一律保留并写入结论，不做选择性报告。
