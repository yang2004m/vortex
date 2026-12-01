# GeoAurora-VL

**Geometry-Constrained Vision-Language Localization of Auroral Vortices in All-Sky Images**
中文：几何约束的全天空极光涡旋跨模态定位方法

本仓库是在已有 Qwen3-VL-Embedding 极光涡旋定位实验基础上的**新增研究项目**：
它保留了上一阶段的冻结语义分支与缓存 embedding，新增了可解释的极光几何结构编码器（AGSE）、
语义—几何候选重排序（GSCR）、几何引导候选生成（GGPG）与几何边界修正（GABR），
并对每一项都做了严格的对照、消融与失败分析。

> **重要：本项目的主要结论是部分否定的。** 几何分支显著优于冻结的视觉语言分支，
> 但无法与“结构量 + 中心先验”的 5 维平凡基线区分开；语义—几何融合没有带来增益；
> 几何边界修正整体中性。所有数字与未执行项见 `reports/Research_Conclusions.md`。

---

## 1. 数据与既有资源（只读，不修改）

| 资源 | 用途 |
|---|---|
| `D:/success/data/真实图片与人工框_150张_20261111` | 150 张 440×440 ASI 图 + 单个人工涡旋框 |
| `D:/success/data/0` | 204 张非涡旋整图（目录约定标签） |
| `D:/success/aurora_morphology_kb` (v0.1) | 形态文本（T1） |
| `D:/success/aurora_vortex_grounding_kb_v0.2` | 视觉描述（T2/T3）、指令、裁剪、审计 |
| `D:/success/Qwen3-VL-Embedding-2B` | 冻结语义编码器 |
| `D:/success/aurora_qwen_embedding_study` | 上一阶段代码、embedding 缓存与 patch 得分（本项目直接复用，不重算） |

## 2. 目录结构

```
config/            baseline.yaml, geometry.yaml（全部超参数）
src/
  common.py        路径/配置/IO/IoU/FOV 掩码
  evaluation/      localization_metrics.py（含单测覆盖的 Recall@K/Pointing/AP）
                   detection_metrics.py（图像级混淆矩阵、bootstrap）
  geometry/        preprocessing.py, skeleton_extractor.py, curvature.py,
                   winding.py, topology.py, reliability.py, geometry_extractor.py,
                   extract_proposals.py
  proposals/       sliding_windows.py, geometry_proposals.py
  fusion/          semantic_scoring.py, linear_fusion.py
  refinement/      geometry_refinement.py
  semantic/        qwen_encoder.py, encode_proposals.py
  visualization/   geometry_overlay.py
experiments/       phase0_baselines.py, phase1_geometry.py, phase2_validity.py,
                   phase3_fusion.py, phase3b_confound.py, phase4_proposals.py,
                   phase5_endtoend.py, phase6_ablations.py, make_figures.py
tests/             test_evaluation.py（18 个用例）
data/              annotations/, splits/, raw_images/（不存原始图）
results/           phase0 … phase5_refinement, ablations
figures/           Paper_Figures/（Figure1–10，PNG 300dpi + PDF）
reports/           8 份报告 + 运行日志
run_all.py         端到端（可断点续跑）
```

## 3. 复现

```powershell
$env:PYTHONPATH = "D:\success\GeoAurora-VL\src"
& D:\success\.venv\Scripts\python.exe -m pytest tests -q      # 18 passed
& D:\success\.venv\Scripts\python.exe run_all.py              # 全部阶段（缺什么跑什么）
& D:\success\.venv\Scripts\python.exe run_all.py --list       # 阶段表
```

依赖：`Reproducible_Code/requirements.txt`（PyTorch 2.5.1+cu124、Transformers 4.57.1、
qwen-vl-utils、scikit-image、scikit-learn、pandas、matplotlib、pytest）。

硬件：RTX 2060（6 GB）+ 20 逻辑核；几何特征约 45 ms/候选，Qwen 编码约 60 候选/s
（12,907 个候选耗时 215 s）；几何候选生成 0.30 s/图。

## 4. 关键脚本命令

```powershell
python experiments/phase0_baselines.py                      # Phase 0 审计与基线复现
python experiments/phase1_geometry.py --sets regions        # 区域级几何特征
python experiments/phase1_geometry.py --sets medium,large   # 窗口级几何特征
python experiments/phase2_validity.py                       # 几何特征有效性（Gate 1）
python experiments/phase3_fusion.py --scale medium          # 固定候选上的融合（Gate 2）
python experiments/phase3b_confound.py                      # 中心/结构量混淆控制
python experiments/phase4_proposals.py                      # 几何候选与覆盖分析
python src/semantic/encode_proposals.py                     # 新候选的 Qwen 编码
python src/geometry/extract_proposals.py --shard 0 --nshards 3
python experiments/phase5_endtoend.py                       # 端到端 + 边界修正
python experiments/phase6_ablations.py                      # 消融
python experiments/make_figures.py                          # Figure 1–10
```

## 5. 报告索引

| 文件 | 内容 |
|---|---|
| `reports/Baseline_Audit_Report.md` | Phase 0：评价缺陷、单测、数据划分、基线复现、框审计 |
| `reports/Geometry_Feature_Report.md` | 几何特征有效性与 Gate 1 |
| `reports/Fusion_Experiment_Report.md` | 固定候选融合、混淆控制、Gate 2 |
| `reports/Proposal_Refinement_Report.md` | 候选覆盖与边界修正 |
| `reports/Ablation_Study.md` | 特征组/尺度/文本库/预处理/可靠性消融 |
| `reports/Failure_Case_Analysis.md` | 逐案失败分析与五类机制 |
| `reports/Research_Conclusions.md` | RQ1–RQ5、三项贡献判定、局限、下一步 |
| `reports/GeoAurora_VL_Method.md` | 方法、数学定义、超参数 |
| `reports/annotation_quality_report.md` | 标注质量与可导入复核清单 |

## 6. 伦理与诚实性声明

- 未修改任何原始数据；未使用随机向量或模拟结果；
- 所有阈值/超参只在验证集选择，测试集只评价一次；
- 冻结语义分支与几何分支使用**完全相同**的候选集合做公平比较；
- 发现的标签泄漏（融合特征矩阵误含标签列）已修正并在报告中披露；
- 未执行的实验（8B、4B grounding、Grounding DINO、YOLO、少样本扫描、跨站点）
  在 `Research_Conclusions.md` §6 逐条列出原因。
