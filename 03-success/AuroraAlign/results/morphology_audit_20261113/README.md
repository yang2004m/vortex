# ASI morphology audit (2026-11-13)

This module is a label-blind, frozen-vision-model **candidate annotation audit**, separate from AuroraAlign training/evaluation. It does not train a backbone or adapters, change folds, or overwrite images/boxes. Output: `AuroraAlign/results/morphology_audit_20261113`.

## Inputs and views

- 150 provided positive-source records from `D:/success/data/真实图片与人工框_150张_20261111/annotations.json`.
- 204 existing images in `D:/success/data/0`, with no assumed local morphology truth.
- v0.1 80 English descriptions; v0.2 32 English visual descriptions. Instruction variants are excluded.

Each region has full-image red-box view, target crop, and context crop at **1.5 times the target width and height** (not 1.5 added to each side). Original float xyxy remains unchanged. Integer crops use floor/ceil; context clips at the image boundary. Full boxed views are for review, not classifier input. The VLM sees only two image tensors and the frozen prompt, not source labels, filenames, IDs, folds, or banks.

Negative-source candidates use image-only fixed square windows at 0.18/0.26/0.36 of min(image dimensions), contrast ranking inside an elliptical FOV proxy, and center separation. Five ranked proposals are retained; only the top proposal per image is audited. This is a limited diagnostic proposal policy, not exhaustive aurora detection. Proposals may be artifacts or diffuse light. Their morphology is never assumed negative.

## Model and reproducibility

Local `D:/success/Qwen3-VL-4B`, Transformers 4.57.1, PyTorch 2.5.1+cu124, bitsandbytes 0.50.2. NF4 double quantization, float16 compute, SDPA, frozen parameters and inference mode. The generation model is distinct from the embedding model; no embeddings or training weights are updated. The schema and exact prompt are saved in inference-config snapshots. See [official model usage](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and [quantization documentation](https://huggingface.co/docs/transformers/quantization/bitsandbytes).

Primary annotation uses greedy decoding. The preselected pilot consists of ten records from each source, ordered by deterministic hashed region IDs. All twenty are repeated with sampling temperature .35/top_p .9; this measures decoding sensitivity of one quantized model, not agreement of independent experts or independent models. Batch grouping can change numerical behavior; batch sizes are recorded. Model confidence is subjective and uncalibrated.

Failed JSON is retained in `raw_failures`; a schema-only retry reminds the model to output at least one label and a full evidence sentence. It does not insert morphology labels. Raw responses are never replaced by invented visual evidence. Retry rows are flagged for review. If schema retries still fail, the missing/invalid count remains explicit.

After repeated malformed categories (including `spiral|curl`) or full-enumeration echoes, `quarantine_failures.py` creates explicit **pipeline abstention** records. These have `annotation_origin=pipeline_abstention_after_schema_failure`, `schema_fallback=true`, uncertain morphology/winding and unknown features. They preserve the model's evidence sentence verbatim and archive every earlier response. The sentence/confidence is not accepted as a valid classification. Exported-record totals and schema-valid model-response totals are reported separately. These records are neither silently repaired model labels nor successful model classifications.

The 20-image pilot produced 55% core repeat agreement, no clear Spiral labels, and all 20 rows need review. This is a serious limitation. The pilot gate only allows an **exploratory review-candidate batch**, not scientifically accepted labels. Pilot output, contact sheets and the gate decision remain separate. “Diffuse” output may conflate soft/blurred arc boundaries with diffuse morphology and should be reviewed carefully.

## Compatibility method

`compatibility.py` maps each of the 112 sentences to explicit required conditions; the table is saved in `text_condition_spec.json`. It composes independently generated visual observations with these conditions. It is **not direct per-sentence VLM judging**, **not Qwen embedding similarity**, and **not expert ground truth**. Unmeasured properties such as sharpness, width, dark gaps or specific instance relations remain unknown instead of being inferred from folder labels or missing keywords.

All mapped conditions supported => match. Explicit contrary observation => mismatch. Some supported and remainder unmeasured => partial. Insufficient or unreliable visibility => unknown. Low model contrast, uncertain winding and repeated core disagreement force unknown. Texts containing label-policy decisions are unknown. Repeated feature-only differences are review flags; inspect condition-level records before accepting any pair.

Manual condition mapping is itself a candidate interpretation; it can omit nuances. Use the original English, raw visual evidence and all three views for expert correction. Mismatch rates across a mixed collection mainly reflect region prevalence, not whether the scientific definition is wrong. Do not optimize a text library using the whole collection and then reuse its original test folds as unseen evaluation.

`eligible_for_supervised_training=false` and `expert_verified=false` for all automatic annotations/pairs. Even auto_unverified+match is only a candidate for expert review. Unknown source regions are not negatives. Original model-assisted boxes are not exhaustive annotations or verified Spiral/Curl labels.

## Commands

Run from `D:/success` with its `.venv/Scripts/python.exe`:

```powershell
.\.venv\Scripts\python.exe AuroraAlign\src\morphology_audit\prepare.py
.\.venv\Scripts\python.exe AuroraAlign\src\morphology_audit\infer.py --phase pilot --batch-size 4
.\.venv\Scripts\python.exe AuroraAlign\src\morphology_audit\infer.py --phase pilot --retry-invalid --batch-size 4
.\.venv\Scripts\python.exe AuroraAlign\src\morphology_audit\export.py --phase pilot
.\.venv\Scripts\python.exe AuroraAlign\src\morphology_audit\compatibility.py --phase pilot
.\.venv\Scripts\python.exe AuroraAlign\src\morphology_audit\report.py --phase pilot
```

Before batch inference, inspect pilot sheets and set `visual_review_completed` only with an actual review; inference refuses without the gate. Then use `--phase batch` for infer/export/compatibility/report. Infer resumes completed raw records. Do not rerun prepare with changed inputs in an existing audit directory. Never silently overwrite experts' future edits; use new dated runs for protocol changes.

CSV uses UTF-8 BOM, nested list/dict cells are JSON; JSONL uses native arrays, dictionaries and booleans. `source_origin` is provenance, not a morphology label. `review_priority.csv` contains blank expert-review fields; write signed adjudication to a separate file instead of replacing model responses. Human annotations remain the authority on their original task; new morphology requires separate verification.

## Files

`morphology_annotations.csv/.jsonl`, `image_text_compatibility.csv`, `review_priority.csv`, `morphology_contact_sheets/`, `annotation_quality_report.md`, `image_text_mismatch_report.md` are the requested final files. Additional manifests, raw generations, repeat-stability table, text-condition table, summaries and audit validation make the result traceable. Pilot files are under `pilot/`; do not mix them with full-batch counts.
