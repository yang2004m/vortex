# AuroraAlign-SP

**Semantic-Preserving Local Vision-Language Alignment for Auroral Vortex Localization**

在冻结 Qwen3-VL-Embedding-2B 的前提下，研究**科学形态文本之间的语义关系能否在局部跨模态对齐中被保留**，
以及这种保留是否真的转化为**文本条件性的定位能力**（而不是只提高二分类分数）。

> 本仓库是 `D:\success\AuroraAlign` 的后续研究线（SP = semantic preserving）。
> 上一轮已证明：轻量适配器显著改善粗定位，但训练后文本库**全维坍缩**，
> 科学文本与随机原型、可学习原型给出完全相同的结果。
> 本轮目标：先把坍缩**定量审计清楚**（Phase 0），再设计**关系保持损失**（Phase 2）并用
> **文本条件定位基准**（Phase 3）检验多模态是否真正成立。

---

## 1. 快速开始

```powershell
$env:PYTHONPATH = "D:\success\AuroraAlign-SP\src;D:\success\AuroraAlign\src;D:\success\GeoAurora-VL-v2\src"
cd D:\success\AuroraAlign-SP

& D:\success\.venv\Scripts\python.exe -m pytest tests -q          # 7 个诊断单测
& D:\success\.venv\Scripts\python.exe experiments\run_all.py --list
& D:\success\.venv\Scripts\python.exe experiments\run_all.py       # 断点续跑
& D:\success\.venv\Scripts\python.exe experiments\run_all.py --device cuda
```

## 2. 目录

```
configs/sp.yaml                路径、协议、审计范围、TSRP 超参网格
src/sp/common.py               配置/日志/路径/文本库读取（复用 AuroraAlign 的缓存）
src/sp/diagnostics.py          全维表示诊断（余弦分布、谱、Fisher、角距离）
src/sp/trainer.py              逐 epoch 记录表示诊断的训练器（Phase 0d / Phase 2 共用）
experiments/phase0a_inventory.py        项目继承与文件核对
experiments/phase0b_text_collapse.py    文本侧坍缩（原始 vs 45 个训练后 checkpoint）
experiments/phase0c_image_collapse.py   图像侧坍缩 + 跨模态匹配
experiments/phase0d_epoch_dynamics.py   坍缩发生在第几个 epoch
experiments/write_report_phase0.py      从 CSV 生成审计报告（不手抄数字）
results/phase0/                全维审计数据
figures/Paper_Figures/         FigP0_CollapseDynamics
reports/                       phase0_inventory.md、phase0_representation_audit.md
tests/                         诊断定义的单测
Reproducible_Code/             代码/配置/依赖快照
```

## 3. Phase 0 结论（Gate 0，实测）

| 问题 | 判定 | 关键数字 |
|---|---|---|
| 是否存在全维文本坍缩？ | **是** | 中心化有效秩 15.30 → **1.03**；正-正余弦 0.817 → **0.997**；类内散度 0.168 → 0.003 |
| 是否只有类别方向集中？ | **否** | 类内余弦 0.997，同类成员之间也几乎重合 |
| 图像端是否也坍缩？ | **是** | 区域中心化有效秩 33.11 → **1.16** |
| 多折多种子是否重复？ | **是** | 45 个 checkpoint：文本 [1.010, 1.078]、图像 [1.047, 1.277] |
| 何时发生？ | **1–2 个 epoch** | epoch 0 秩 4.08 → epoch 1 1.44 → epoch 9 1.045 |

同时：Fisher 比 0.6 → 1491（类别可分性暴涨），即**结构是被“换”掉的**，不是自然保留的。
详见 `reports/phase0_representation_audit.md`。

## 4. 约束（贯穿全部阶段）

1. 不新增外部 ASI 数据、不新增人工框；
2. 冻结 Qwen 主干，只训练轻量适配器；
3. 训练/测试按日期组严格分离，阈值只在折内验证集选；
4. 未标注 Patch 不当负例；不假设每个涡旋都符合所有形态描述；
5. **不得把“向量变分散”当作语义保持成功**，必须同时报告定位、拒检与文本条件敏感性；
6. 保留全部负结果与失败案例。
