# AuroraAlign-MSP

**Morphology-Aware Selective Vision-Language Alignment for Auroral Vortex Localization in All-Sky Images**

本仓库是一个**独立**的科研实验项目（`D:\success\AuroraAlign-MSP`），只读引用旧项目
`D:\success\AuroraAlign` 的 ASI 图像、人工框、文本知识库、Embedding 缓存与 Codex 原生视觉审计；
**没有修改**任何原始图像、标注、文本库、模型权重或审计文件。

> 核心问题不是“再提高几个点”，而是在**弱标签**条件下，用受控实验回答：
> ① 形态正确的区域—文本配对是否比类别级全配对更有表达力？
> ② 这种优势是否来自语义相容性，而不是配对数量/频率或更多监督？
> ③ 它是否真正改善完整 ASI 图像上的涡旋定位与拒检？

---

## 1. 快速开始

```powershell
$py = "D:\success\.venv\Scripts\python.exe"
cd D:\success\AuroraAlign-MSP

& $py -m pytest tests -q          # 17 个单元测试
& $py run_all.py --list           # 查看阶段与完成状态
& $py run_all.py                  # 断点续跑全部阶段
```

单阶段：

```powershell
& $py experiments\phase0_audit.py                  # 数据/弱标签审计
& $py experiments\encode_embeddings.py             # 冻结 Qwen 向量（GPU）
& $py experiments\phase1_pairing.py                # MAPC 配对库
& $py experiments\phase2_frozen_diagnostics.py     # 冻结诊断
& $py experiments\reproduce_baseline.py            # 复现旧基线
& $py experiments\phase3_pilot.py                  # 单折 pilot
& $py experiments\phase4_full_cv.py --group g1     # 完整五折（可并行 3 组）
& $py experiments\phase5_semantic_tests.py         # 文本条件/反事实
& $py experiments\phase6_statistical_analysis.py   # 配对统计 + Gate
& $py experiments\make_figures.py                  # Figure 1–9
& $py experiments\write_reports.py                 # 最终报告（含中文总结）
```

完整五折可以三个进程并行（互不写同一文件）：

```powershell
Start-Job { & $py experiments\phase4_full_cv.py --group g1 }
Start-Job { & $py experiments\phase4_full_cv.py --group g2 }
Start-Job { & $py experiments\phase4_full_cv.py --group g3 }
```

---

## 2. 目录

```
configs/            paths.yaml data.yaml pairing.yaml model.yaml training.yaml evaluation.yaml
data/
  manifests/        region_manifest.csv (354)  text_manifest.csv (112)
  splits/           outer_folds.csv  inner_folds.csv
  weak_annotations/ region_weak_labels.jsonl  compatibility_standardized.csv/.jsonl
  pair_matrices/    pairing_p0|p1|p3.csv  pairing_p2_seed{0,1,2}.csv  pairing_p2u_seed*.csv
                    fold_{0..4}/train_pairs*.csv
  text_bank/        probe 文本（Phase 5）
  cached_embeddings/region_emb.npz  text_emb.npy  probe_emb.npy  *_meta.json
src/
  audit/            文本可观察性解析、M/P/X/U 标准化
  data/             区域/文本/候选窗口/冻结向量的统一加载
  pairing/          MAPC：P0/P1/P2/P3 + 数量/频率守恒的随机对照
  models/           SLVA 残差适配器、类别原型基线
  losses/           区域 CE、多正例选择性对齐、表示保持
  training/         单次训练、内层验证选参、五折编排、评分器
  evaluation/       定位/拒检/区域指标、逐图指标、聚类 bootstrap
  visualization/    统一图样式
experiments/        phase0…phase6 + 复现 + 作图 + 报告
checkpoints/        full/<method>/fold*_seed*.pt    pilot/
predictions/        （pilot 预测在 results/phase3/predictions）
results/            phase0…phase6、final_comparison.csv
figures/            Fig1–Fig9（png + pdf，300 dpi）
reports/            全部实验报告 + EXECUTIVE_SUMMARY_中文.md
tests/              单元测试（配对规则、损失、指标、适配器）
```

---

## 3. 数据与弱标签（必须知道的限制）

| 项目 | 事实 |
|---|---|
| 区域 | 354 个（150 个人工框正区域 + 204 个生成的负来源区域），每图 1 个区域 |
| 文本 | 112 条（v0.1 80 + v0.2 32）：正类 36、负类 53、边界/上下文/歧义 23 |
| 相容性 | 354×112 = 39,648 条，M 2,385 / P 9,500 / X 12,795 / U 14,968 |
| 来源 | **Codex 原生视觉审计**；`review_status=auto_unverified`、`expert_verified=False`、`eligible_for_training=False` |
| 真值等级 | 全部记为 `source_type=codex_native_vision`, `verification_status=unverified` |

- `confidence` 是模型自报值，**不是校准概率**，只用于固定的可靠性分层规则；
- Partial / Mismatch / Unknown **从不合并为负类**；Unknown 不进入任何损失；
- Mismatch 不作为细粒度困难负例，负例只用**类别级**负描述；
- **标注退化性**：80 个进入 P1 的正区域只有 **7 种**不同的 Match 文本集合，
  其中 46 个区域共享同一组 3 条文本（T018/T020/G_P08）→ 区域级形态特异信息非常有限。
  这直接限制了“选择性 vs 随机”的对比空间，详见 `reports/weak_pairing_statistics.md` §4.1。

## 4. 协议要点

| 约束 | 实现 |
|---|---|
| 外层五折 | 直接复用 AuroraAlign/AuroraAlign-SP 的 `date_group` 五折，与其他基线同一批测试图像 |
| 内层验证 | 每个外层训练集内再留出一组事件；**选参与早停只用内层验证** |
| 拒检阈值 | 内层验证的 F1 最优点，应用到外层测试 |
| 候选集 | 固定的多尺度滑窗（81,352 个窗口，来自冻结缓存），所有方法、所有文本完全相同 |
| 训练预算 | 所有方法相同的 epoch/优化器/学习率网格/早停耐心/种子 |
| 主指标 | Recall@5 IoU≥0.5；次要 Mean Best IoU@5 / R@5@0.3 / R@5@0.75 / Pointing@1 / FPR / Region AUC |
| 统计 | 逐图配对差 + 按 `date_group` 整组重采样的 cluster bootstrap（2000 次）+ 符号检验 |
| AP | **拒绝计算**（标注完整性未知） |
| 复现 | 用旧 12+12 文本库跑同一评价代码：R@5@0.3=0.4978、R@5@0.5=0.1320、Mean IoU=0.3032，与旧报告逐位一致 |

## 5. 结果与结论

完整结果见 `reports/EXECUTIVE_SUMMARY_中文.md`、`results/final_comparison.csv` 与
`reports/statistical_analysis.md`。5 折 × 3 seeds 的主结果（R@5@0.5）：

| 方法 | R@5@0.5 | Mean IoU@5 | FPR |
|---|---|---|---|
| A8 非语言类别原型 | **0.471** | **0.511** | 0.254 |
| A7 选择性双端 + 保持 | 0.470 | 0.507 | 0.267 |
| A6 选择性双端 | 0.464 | 0.506 | 0.295 |
| A2 双端全类别 | 0.462 | 0.500 | 0.316 |
| A3h 选择性（仅 Silver-High） | 0.450 | 0.497 | 0.308 |
| A4u 强随机（配错文本） | 0.427 | 0.494 | 0.224 |
| A4 数量+频率匹配随机 | 0.403 | 0.479 | 0.304 |
| A3 选择性 | 0.374 | 0.478 | 0.280 |
| A1 全类别图像端 | 0.354 | 0.462 | 0.446 |
| A5 软配对 | 0.280 | 0.447 | 0.479 |
| A0 冻结 | 0.211 | 0.342 | 0.431 |

**核心结论（负结果 + 一条正面机制）**

1. **Gate 3 / Gate 5 不通过**：A3−A4 = −0.024（95% CI [−0.079, +0.027]），A3−A1 = +0.022
   （CI [−0.040, +0.083]）——形态感知选择性配对没有定位收益。
2. **最强方法完全不用文本**：A8 非语言类别原型 0.471，显著优于 A1（+0.100，CI [+0.024, +0.177]）；
   A2/A6/A7 也显著优于 A1，但与 A8 无显著差异 → 收益来自“可学习的类别方向”。
3. **Gate 4 部分成立**：A3 的文本条件响应在弱形态标签一致性上显著优于随机（名次 Δ=+0.28，
   CI [+0.10, +0.46]），改写稳定性也更高（Δ=+0.056）——语义一致性与粗定位是**解耦**的。
4. **软配对有害**：A5 显著差于 A4u（−0.127，CI [−0.191, −0.060]）。
5. **文本适配器坍缩**：A6/A7 的 Text ER 85.8 → 36.2/21.8，正负质心余弦 −0.999/−0.986。
6. **标注退化**：80 个有配对区域只有 7 种 Match 集合，频率匹配随机置换与真实配对重合 98.6%。

## 6. 诚实性声明

- 所有报告中的数字由 `experiments/phase*.py` / `write_reports.py` 从 `results/**/*.csv|json`
  生成，**不手抄**；
- 负结果全部保留：若 A3 未优于 A4/A1，报告直接写“不成立”，不做选择性报告；
- 不把 Codex 的 Match 当作专家真值，不把热力图变化当作“理解了形态语义”，
  不把文本 Effective Rank 的数值当作创新成功的证据；
- 不凭单个最佳随机种子报告；所有结论基于 5 折 × 3 种子与可追溯预测文件。

## 7. 环境

见 `requirements.txt`（Python 3.10、torch 2.5.1+cu124、transformers 4.57.1）。
GPU：NVIDIA RTX 2060 6.4 GB（足以运行冻结的 Qwen3-VL-Embedding-2B 编码，编码 354 个裁剪 + 130 条文本）。
适配器训练本身在 GPU 上只需数秒到数十秒/次。
