# Morphology evaluator contract

`code/evaluate_morphology.py` provides `prepare_inputs(root)` (aliases:
`make_source_inputs`, `prepare_protocol`) and
`evaluate_checkpoint(root, checkpoint_path, name, stage, arm, seed,
device='cuda:0', strength_override=None)`.

The root runner must first freeze `config.json` and
`results/input_manifest.csv`. `prepare_inputs` checks the unchanged 4380/1095
manifest digest, the 1095 validation paths/pixel hashes/labels, the accepted
39-image/45-box historical binding and the accepted AI-selected 40-negative
manifest. It freezes absolute source paths and SHA256 hashes, all four map
definitions, six uniformly selected path-order cases and the date folds.
The fixed date rule is zero-based sorted unique YYYYMMDD index modulo 3 equal
to 2 for confirmation; exact expected counts are development 27 images/32
boxes and confirmation 12 images/13 boxes. All 39 images were previously
observed, so confirmation is an internal historical-data diagnostic.

Only `stage='confirmation'` and `stage='mechanism_alpha_*'` open the full
39-image localization diagnostic. Other stages load localization pixels only
for development. Their 24 summary rows contain eight measured development
rows and 16 confirmation/all rows with `status='withheld'` and null metric
values. Known image/GT counts remain visible. Full 1095-image classification
and the separate 40-image shared negative guardrail are evaluated in each
stage. Negative localization F1 and recall are always JSON null.

Opening confirmation requires `results/selection.json` with `status='locked'`,
`locked=true`, and `selection_scope='development'`. The requested arm/seed must
be in `confirmation_plan`; seed 2026 weights must match the corresponding
`screen_checkpoint_sha256` entry when present. Mechanism evaluation is limited
to `diagnostic_arm`. The selection file SHA is bound to evaluation identity.

Outputs are confined to `results/evaluation/<stage>/<arm>/seed_<seed>/`.
Every identity binds checkpoint, input, protocol, folds, evaluator/model/source
code SHA256 hashes, device, torch version and saved/runtime branch strength.
Reusing a directory with a different identity is rejected. A strength change
requires a distinct stage directory. Source weights may use arm `source` or
`baseline`, while construction always uses the baseline path.

Each inferred localization image has JSON metadata and a Unicode-safe NPZ
containing four native maps (20 or 80 square), four resized 440-square maps,
four normalized 440-square maps and optional 80-square auxiliary arc response.
Every array must be finite and has a dtype/shape/content SHA256. Metadata binds
weights/input/GT/fold, the NPZ has a SHA256, and the directory index binds JSON
and NPZ files. Cached normalization and class decisions are recomputed for
validation. Classification predictions have a separate SHA256 seal. Completed
evaluations seal every output artifact. Tampered, orphaned or mismatched caches
are preserved and rejected rather than overwritten. Windows replacements retry
transient sharing violations and retain failed temporary files.

The evaluator returns `classification`, `localization_summaries` (24 rows),
`negative_summaries` (8 rows, `fold='shared_guardrail'`), `parameters`,
`parameter_count`, `trainable_parameter_count`, `checkpoint_sha256` and `paths`.
The runner should rank only the row with `fold='development'`,
`map='M3_PSA_x_SAF'`, `gate='ungated'` using `f1` and `tp`; the negative guardrail
uses the same map/gate with `fp_per_image`. Parameter counts describe the strict
reloaded model; optimizer freezing is not serialized by a PyTorch state dict.

CPU validation: `D:\CodexEnvs\classification\python.exe
code\test_evaluate_morphology.py`. Twelve tests passed, including strict exact
IoU > 0.5, maximum-cardinality one-to-one matching, eight-connectivity and all
components including area one, 20/80 grids, nonfinite rejection, null negative
F1/recall, disjoint date-fold coverage, confirmation pixel withholding, locked
confirmation plan checks, Unicode cache roundtrip and cache tamper rejection.
Evidence and current file hashes are in `checks/evaluation_cpu_tests.json`.
No GPU training or GPU inference was run by this implementation task.
