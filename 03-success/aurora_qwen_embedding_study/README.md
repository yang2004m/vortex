# aurora_qwen_embedding_study

Zero-shot cross-modal study of **Qwen3-VL-Embedding-2B** on ground-based
all-sky imager (ASI) aurora images: can a pretrained vision–language embedding
model recognise, and *localise*, auroral vortices from scientific text alone?

This repository contains the complete, runnable experiment pipeline
(data audit → text knowledge libraries → embedding extraction → similarity →
multi-scale patch localisation → context fusion → evaluation → figures).

> Every number in `reports/` and `results/` was produced by actually running
> the code on the data in this workspace with the local
> `Qwen3-VL-Embedding-2B` weights. Nothing is simulated. Items that could not
> be executed are listed explicitly in `reports/research_findings.md` §7.

---

## 1. Data (read-only, never modified)

| source | content | use |
|---|---|---|
| `D:/success/data/真实图片与人工框_150张_20261111` | 150 ASI images (440×440) with one human-confirmed vortex box each | E1 positives, E2 GT crops, E3/E4 localisation |
| `D:/success/data/0` | 204 ASI images from the non-vortex class directory | E1 negatives, E2 negative regions, E3 false-positive probe |
| `D:/success/aurora_morphology_kb` (v0.1) | screened morphology texts with `Vortex` / `Non-Vortex` / `ambiguous` labels | T1 |
| `D:/success/aurora_vortex_grounding_kb_v0.2` | 32 visual descriptions (12 positive_region, 8 hard_negative_region, 8 context, 4 boundary), 32 grounding instructions, target/context crops, audits | T2, T3, I0 |
| `D:/success/Qwen3-VL-Embedding-2B` | official HuggingFace weights | encoder |

Image provenance notes (see `reports/data_audit_report.md`):
* all 150 annotated images are byte-identical copies of files in `data/1` and
  `data/11`, i.e. they come from the vortex class directory of the original
  binary dataset;
* `data/0` is the non-vortex class directory (directory-convention label, **not**
  individually re-reviewed);
* the boxes are *model-assisted, human-confirmed* single boxes
  (`annotation_provenance = Human selection/edit assisted by existing model
  candidates`), and `annotation_complete` is unknown.

## 2. Repository layout

```
config/config.yaml          all parameters (model, patches, crops, eval protocol)
config/environment.txt      auto-generated runtime audit
src/audit_data.py           data / annotation / KB audit + split construction
src/load_qwen_embedding.py  official-model wrapper: batching, OOM back-off, cache
src/qwen3_vl_embedding_official.py   verbatim copy of the official model script
src/encode_texts.py         T0/T1/T2/T3 text libraries + text embeddings
src/encode_images.py        whole images, GT crops (4 factors), random-crop control
src/generate_patches.py     multi-scale sliding windows + patch/context embeddings
src/compute_similarity.py   E1/E2/E3/E4 similarity matrices and region scores
src/generate_predictions.py NMS + top-K candidate boxes (needs no GT box)
src/evaluate_classification.py  E1/E2 binary metrics, paired crop-vs-full tests
src/evaluate_localization.py    Recall@K, pointing game, IoU, oracle bounds
src/statistical_analysis.py     event-level bootstrap CI, McNemar, ablation, cost
src/generate_heatmaps.py    patch → image heat maps (+ coverage maps)
src/make_figures.py         Figures 1–7 (PNG + PDF)
run_all.py                  resumable end-to-end runner
data/      annotations, text libraries, splits (generated)
embeddings/ text / full_images / target_crops / patches (generated, cached)
results/   E1_full_image, E2_target_crop, E3_patch_localization, E4_context, ablation
figures/   patch_heatmaps, paper_figures
reports/   audit, tables 2–6, statistics, research_findings
```

## 3. Environment

```powershell
# verified interpreter (torch 2.5.1+cu124 already present in this env)
D:\success\.venv\Scripts\python.exe

# the study's own dependencies were installed into that venv
# (transformers 4.57.1, qwen-vl-utils 0.0.14, accelerate)
```

GPU: NVIDIA RTX 2060 (6 GB, sm_75). The model is loaded in **float16**
(Turing has no native bfloat16); the official checkpoint is stored in
bfloat16 — this is a documented approximation, not a change of weights.

## 4. Running

```powershell
$env:PYTHONPATH = "$PWD\src"
& D:\success\.venv\Scripts\python.exe run_all.py            # everything (resumable)
& D:\success\.venv\Scripts\python.exe run_all.py --only E3  # single stage
& D:\success\.venv\Scripts\python.exe run_all.py --list     # stage table
```

Individual stages are plain CLIs, e.g.

```powershell
python src/audit_data.py
python src/encode_texts.py
python src/encode_images.py
python src/generate_patches.py --split both --neg-limit 60
python src/compute_similarity.py
python src/generate_predictions.py
python src/evaluate_classification.py
python src/evaluate_localization.py
python src/statistical_analysis.py
python src/generate_heatmaps.py --n 12
python src/make_figures.py
```

All embeddings are cached on disk, keyed by a SHA-256 over
(model, dtype, instruction, pixel budget, exact inputs), so re-running a stage
re-encodes nothing.

## 5. Text strategies

| id | bank | positives | negatives |
|---|---|---|---|
| T0 | handwritten minimal prompts | 6 | 6 |
| T1 | v0.1 screened morphology texts | 24 | 45 |
| T1_balanced | T1 subsampled to equal class size (seed 20261112) | 24 | 24 |
| T2 | v0.2 `positive_region` visual descriptions | 12 | – |
| T2_balanced | T2 positives + v0.1 negatives, size matched | 12 | 12 |
| T3 | v0.2 positive + `hard_negative_region` | 12 | 8 |
| T3_balanced | T3 subsampled to equal class size | 8 | 8 |
| I0 | v0.2 `grounding_instructions` (kept separate, not mixed) | 12 | 8 |

Region scoring: **A** positive-only max, **B** contrastive
`max_V − max_N`, **C** class-prototype cosine difference, plus top-3
mean aggregations.

## 6. Protocols that must not be violated

* the ground-truth box is never read when the sliding-window search runs, nor
  used to filter candidates;
* thresholds / fusion weights are selected on the **validation** split only;
* cropping is evaluated as a *diagnostic*, not as detection performance;
* AP50 / mAP50-95 are not reported because the annotation is incomplete and no
  background ground truth exists.
