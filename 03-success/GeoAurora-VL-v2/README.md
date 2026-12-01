# GeoAurora-VL v2

**Geometry-Regularized Local Cross-Modal Alignment for Data-Efficient Auroral Vortex Localization**
几何正则化的局部跨模态对齐——面向少样本 ASI 极光涡旋定位

本目录是 v2 研究方向（在 `D:\success\GeoAurora-VL` 的基础上）的独立项目：
冻结 Qwen3-VL-Embedding-2B，只训练**轻量残差投影器**（1.0–2.1 M 参数），
把"图像区域 ↔ 极光形态文本"的局部对齐在嵌入空间里做少量修正，
再用适配后的跨模态分数做自由定位、拒检与局部框搜索。

> **结论先说**：适配器在**粗定位**上稳健优于冻结 Qwen（事件级 5 折 CV：
> R@5@IoU0.3 **+0.230**、Mean Best IoU **+0.085**、Pointing@1 **+0.188**，5/5 折一致）；
> **严格框召回（IoU 0.5）与拒检 FPR 的改善不稳健**（+0.027 ± 0.063、−0.213 ± 0.243）；
> **几何正则没有独立增益**。详见 `reports/V2_Research_Conclusions.md`。

---

## 1. 不可更改的约束如何被遵守

| 约束 | 实现 |
|---|---|
| 不采集新数据 | 只用现有 150 框 + 204 非涡旋整图 + 已缓存 embedding |
| 保留视觉—语言多模态为核心 | 分数完全由适配后的图文匹配驱动（`cos(z',t')`），唯一输入是冻结多模态 embedding |
| 不用中心/亮度/结构密度作为依据 | 适配器输入只有 2048 维 embedding；这三个先验被作为**必须超越的基线**报告 |
| 不使用真实框辅助测试选择 | 候选为固定滑窗；阈值只在验证集选；框搜索只由跨模态分数驱动 |
| 不重训主干 | 主干冻结，`data/cache` 中的 embedding 直接复用 |

## 2. 目录

```
config/v2.yaml                  全部超参数（数据、适配器、损失、定位、评价）
src/v2common.py                 路径 / 划分 / 文本库 / I/O
src/data/regions.py → experiments/phase2_samples.py   区域训练集构建
src/data/encode_negatives.py    为全部非涡旋图像补齐窗口 embedding（拒检用）
src/data/encode_augment.py      形态保持增强视图（一致性约束用）
src/data/window_pixels.py       窗口亮度/缩略图（基线用）
src/models/adapter.py           残差投影器 + 损失（L_cls / L_con / L_geo）
src/train/pipeline.py           训练循环、配置表、模型存取
src/eval/localize.py            候选表、打分、NMS、自由定位与拒检指标
experiments/phase1_data_check.py       Phase 1 数据审计
experiments/phase2_samples.py          Phase 2 区域样本（含 ignore 规则）
experiments/phase3_train.py            Phase 3–6 训练与验证选择
experiments/phase8_compare.py          Phase 8 主对比（含 4 个基线）
experiments/phase8_boxsearch.py        Phase 8 局部框搜索
experiments/phase8_stats.py            配对统计（逐图 + 事件聚类）
experiments/phase9_reliability.py      Phase 9 事件级 5 折 CV × 3 seeds
experiments/phase_ablation.py          A1–A6 消融
experiments/make_figures_v2.py         图 1–7
experiments/write_v2_reports.py        从结果文件生成报告（不手抄数字）
tests/                                 v2 适配器/损失/定位单测
results/                               phase1…phase9, ablations
figures/Paper_Figures/                 V2_Fig1–7（PNG 300dpi + PDF）
reports/                               8 份报告
run_all.py                             端到端（可断点续跑）
```

## 3. 复现

```powershell
$env:PYTHONPATH = "D:\success\GeoAurora-VL-v2\src;D:\success\GeoAurora-VL\src"
& D:\success\.venv\Scripts\python.exe -m pytest tests -q       # 8 passed
& D:\success\.venv\Scripts\python.exe run_all.py               # 缺什么跑什么
& D:\success\.venv\Scripts\python.exe run_all.py --list
```

依赖：`Reproducible_Code/requirements.txt`。
GPU 只在编码新候选/增强视图/框搜索时使用；适配器训练是 CPU 上的 2048 维向量运算（秒级）。

## 4. 报告索引

| 文件 | 内容 |
|---|---|
| `reports/V2_Data_Audit.md` | Phase 1：可用数据、事件数、embedding 清单、监督边界 |
| `reports/V2_Sample_Construction.md` | Phase 2：区域来源、ignore 规则、困难负样本 |
| `reports/V2_Method.md` | 架构、损失、训练/推理协议、复现命令 |
| `reports/V2_Adapter_Training.md` | 各配置参数量/耗时/验证表现、训练曲线 |
| `reports/V2_Comparison.md` | 主对比 + 配对统计 + 平凡先验对照 |
| `reports/V2_Ablation.md` | A1–A6 消融与实测解读 |
| `reports/V2_Reliability.md` | 事件级 5 折 CV、逐折配对、样本依赖 |
| `reports/V2_Failure_Cases.md` | 最差案例与机制 |
| `reports/V2_Research_Conclusions.md` | Q1–Q7 回答、可写/不可写结论、局限 |
| `reports/V2_Next_Stage_Feasibility.md` | 下一阶段可行性（文本对照、框回归、学习曲线） |

## 5. 诚实性声明

- 没有修改原始数据；所有 embedding 来自真实模型输出（缓存复用，SHA-256 校验）；
- 阈值与超参只在验证集/验证折选择，测试集只评价一次；
- 每个结论都给出 canonical split 与事件级 CV 两个口径，两者不一致时以 CV 为准；
- 未执行的实验（AP、随机文本对照、4B grounding、Grounding DINO、YOLO、跨站点、时序）
  在 `V2_Research_Conclusions.md` §5 逐条列出原因。
