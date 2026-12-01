# AuroraAlign-HVRG

**Hierarchical Visual Reasoning-Guided Grounding for Auroral Vortex Localization**
面向极光涡旋定位的层次化视觉推理引导方法。

独立项目 `D:\success\AuroraAlign-HVRG`；对 AuroraAlign、MSP、CSDM、CDG 与 Codex 审计目录**只读**。

> 研究问题：冻结 Qwen3-VL-4B-Instruct 生成的整图/局部/上下文/全局条件描述，
> 能否在冻结 Qwen3-VL-Embedding-2B 语义空间和强视觉基线 D8 之上，
> 提供真实、可靠、可归因的候选重排序增益？

## 1. 快速开始

```powershell
$py = "D:\success\.venv\Scripts\python.exe"
cd D:\success\AuroraAlign-HVRG
& $py -m pytest tests -q
& $py run_all.py --list
& $py run_all.py
```

## 2. 协议

| 项目 | 值 |
|---|---|
| 数据 | 354 区域（150 人工框正例 / 204 图像级负例），112 条文本，81,352 个固定候选 |
| 折 | `date_group` 五折（与旧项目同一批测试图像） |
| 4B | Qwen3-VL-4B，4-bit NF4，冻结，`do_sample=False` |
| 2B | Qwen3-VL-Embedding-2B，2048 维，冻结，官方 instruction |
| 基线 | D8 = CDG 的非语言类别原型（只读预测），R@5@0.5 ≈ 0.4635 |
| 指标 | R@5@IoU≥0.5（主）、R@1、Mean Best IoU、R@5@0.75、FPR |
| 阈值 | 内层验证 F1；测试折不参与任何选择 |

## 3. 实际执行范围（必须与论文一致）

- 正类 150 图：Top-5 候选 × 条件 L / C / H；
- 负类 204 图：Top-1 候选 × 条件 L；
- 所有 354 图：1 条全局描述；
- **未执行**：Top-10/20/40/60 的全量 L/C/H 生成、重复生成稳定性、专家复核、XYWH 精化。

原因：RTX 2060 6 GB 上 4-bit 4B 的生成速度约 1.4–2.7 s/序列，全量 Top-10 × 3 条件
需要数小时到十余小时；项目选择先保证真实生成与冻结重排序的完整闭环，并如实报告候选预算限制。

## 4. 目录

```
configs/            paths / data / qwen_instruct / qwen_embedding /
                    proposal_selection / caption_protocol / fusion / evaluation
data/               manifests, splits, proposal_lists, global_captions,
                    patch_captions, caption_embeddings, image_embeddings,
                    text_knowledge_base
src/models/         instruct_wrapper, embedding_wrapper, caption_encoder,
                    hierarchical_fusion, reliability_gate
src/prompting/      prompts (global / patch / context / hierarchical)
src/proposals/      selection (S0–S4), candidate_oracle
src/generation/     validate_caption
experiments/        phase0 … phase7, write_reports, make_figures
tests/              28 项检查
```

## 5. 关键结果

见 `reports/FINAL_RESEARCH_CONCLUSIONS_中文.md`、`reports/frozen_reranking_results.md`。
在资源受限协议下，H7（完整层次化融合）未超过 H0（D8），且未优于打乱/通用描述对照；
Gate 2/3/4 的逐项判定见最终报告。

## 6. 诚实性声明

- 所有数字由脚本从 `results/` 生成；
- 生成描述没有专家真值，不能把流畅度或余弦相似度当作正确性；
- 完整 JSON 率低（输出被截断）时，报告同时给出“描述可用率”，并保留原始响应；
- 不用测试折选提示词、候选预算、融合系数或阈值；
- 不虚构未执行的全量实验。
