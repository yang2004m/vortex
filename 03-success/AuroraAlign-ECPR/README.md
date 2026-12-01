# AuroraAlign-ECPR

> 新实验请使用 [README_V2.md](README_V2.md) 和 `run_v2.py`。
> `run_all.py` 已切换到 v2 参数入口。下文保留旧实现和历史探索结果，不代表 v2 的验证结果。

Evidence-Constrained Pairwise Ranking for Auroral Vortex Localization.

This repository is the 48 GB cloud-server implementation of `task004.md`. It
uses the frozen Qwen3-VL-4B-Instruct as a pairwise morphology teacher, the
frozen Qwen3-VL-Embedding-2B caches as student input, and the non-language D8
class-prototype model as the mandatory strong baseline.

## Actual status (2026-11-15)

| Gate | Status | Evidence |
|---|---|---|
| G0 environment/data | pass | 354 images = 150 pos + 204 neg, 81,352 candidates, 112 texts; D8 five-fold R@5@0.5 = 0.4760 |
| G1 teacher probe | **fail** | knowledge accuracy 0.694 vs D8 pseudo-preference 0.765; hard-pair gain +0.013 |
| G2 order consistency | **fail** | knowledge A/B consistency 0.489, flip 0.428 |
| G3 graph ranking | **fail** | dev win-count 0.500 vs D8 0.467 (1/30 image), Mean IoU lower |
| G4 strong baseline | **fail** | BT 0.433, BT+D8 0.467, D8 0.467 |
| G5 full CV | forced exploratory, **fail** | 354 images / 9,538 teacher calls: D8 0.4760 > win-count 0.4435 / BT 0.4545 |
| G6 distillation | not run | no localization gain |

The negative result is the result. Do not cite the teacher probe as evidence of
a working localizer.

## Layout

```
configs/        paths, environment, data, proposals, pair selection, teacher prompts
data/           manifests, splits, knowledge base, proposal cache, teacher pairs
src/            data, models, prompts, pairs, ranking, evaluation, visualization
experiments/    phase0 ... phase9, final_reports, make_figures
teacher_outputs/probe_responses.jsonl (4140 calls)
results/        phase0 ... phase9
figures/        F1 ... F8
reports/        environment, migration, baseline, oracle, probe, gate, final
tests/
```

All outputs resolve through `configs/paths.yaml`; no absolute path is hardcoded
in scripts. The source datasets and the original Windows projects are read-only.

## Reproduce on the cloud GPU

```bash
cd /root/AuroraAlign-ECPR
/root/miniconda3/bin/python experiments/phase0_environment.py
/root/miniconda3/bin/python experiments/phase1_pairs.py
/root/miniconda3/bin/python experiments/phase2_teacher_probe.py
/root/miniconda3/bin/python experiments/phase3_analysis.py
/root/miniconda3/bin/python experiments/phase4_knowledge_conditioning.py
/root/miniconda3/bin/python experiments/phase5_graph_ranking.py
/root/miniconda3/bin/python experiments/phase6_uncertainty.py
/root/miniconda3/bin/python experiments/phase7_distillation.py
/root/miniconda3/bin/python experiments/phase8_full_cv.py
/root/miniconda3/bin/python experiments/phase9_mechanism.py
/root/miniconda3/bin/python experiments/final_reports.py
/root/miniconda3/bin/python experiments/make_figures.py
```

`phase7`/`phase8` intentionally exit with `*_SKIPPED_GATE`; they do not train or
fabricate a full cross-validation.

## Model and data notes

- Teacher: `Qwen3-VL-4B-Instruct`, BF16, `do_sample=False`, 160 max new tokens,
  two candidate crops per call, strict four-field JSON.
- Embedding: frozen 2B caches copied from the audited HVRG/CDG pipeline; no
  re-encoding with a different instruction.
- D8: CDG E3 seed 0 checkpoints, five folds, read-only.
- Probe: 60 development images (30 pos / 30 neg) from outer folds 1-4; outer
  fold 0 is never used for prompt or threshold selection.
- Cost: probe 4,140 comparisons / 565.9 s; forced full run 9,538 comparisons / 1,273.7 s; peak 9.72 GB.

## Tests

```bash
python -m pytest tests -q
```

The tests check the strict parser, graph edge budget/connectivity, student
pairwise loss and the required report/source inventory. They do not invent GPU
results.
