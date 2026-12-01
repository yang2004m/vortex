# Finalization complete — historical work log

## Final acceptance

All authorized tasks1/2/4/5 are complete under the documented experimental
scope; task3 is skipped. The final certificate is
`../reports/final_acceptance.json`, with the report at
`../reports/补充实验报告.md`. All12 training runs completed100 epochs, numerical
acceptance passed1,707,393 checks, all46 figures have actual color/grayscale
eight-item QA bound to92 current image hashes, and the final46-figure file/PDF
font audit passed with zero errors. All61 source CSVs remained byte-identical
during the display repair;86 raw report sources and16 frozen source/label/GT
files were rehashed at final acceptance. The original split/data/models remain
unchanged. The follow-up automation `ppcam-1-2-4-5` was successfully PAUSED
after completion to avoid repeated notifications. No further training,
evaluation or report rendering is needed. Everything below is historical.

## Current: second visual QA round

The final numerical acceptance passed. The final report now contains 46 figures
and 86 real source files with zero render/read errors. First actual visual QA
found zero-boundary glyph clipping in 17 figures; those records are preserved.
The source was backed up, and only `_ratio_axis` was changed to retain complete
Line2D/PathCollection glyphs without changing observations, limits or ticks.
Current report source SHA256 is
`985cde573095c02402e55776c07c9ba89211a017ddabf60abefd669498c7efe0`.
Round2 CPU rendering PID51600 has completed and exited. The comparison in
`visual_repair_comparison.json` passed: all 61 source CSVs are byte-identical;
23 figures have changed PNG pixels and are being actually reread by agents.
The first render is preserved at reports_before_visual_repair_20261016_100216.
Unchanged PNGs can use prior actual reviews only when both image hashes match.
After round2 records finish, use `review/consolidate_visual_review.py` to require
all46 current color/grayscale hash-bound passing reviews. Then rerun the frozen
file/font auditor, write final acceptance, and pause the heartbeat only once
everything is truly complete. Do not rerun models or modify frozen v2 sources.

## Numerical phase finished (2026-10-16 09:13 Asia/Shanghai)

Signed v2 completed successfully and PID59896 has exited (external read-only
check). `three_seed_acceptance_v2_20261016_091303_260003.json` reports PASSED,
1,707,393 checks and zero errors. All three seeds now have 19 conditions,
39-image/45-box localization, 360-grid sensitivity and complexity results.
The reporting agent is now completing diagnostic-scope wording and a separate
three-seed clean localization mean/sample-SD table, then rebuilding `reports`
fresh at its original path after safely archiving the stage snapshot. Do not
claim final delivery until file/font audit and actual color/grayscale QA pass.
The older live-state sections below are historical.

The original pipeline (PID 41512) finished all stages and exited on 2026-10-16.
All 12 training runs completed 100 epochs and passed the independent CPU audit
in `training_completion_audit.json`. Do not retrain or change the frozen sources.

The first robustness extension (PID 67940) exited with an auditor schema error
on 2026-10-16 at 08:41:50, after all seed42 numerical work had completed.
`localization_summary.csv` uses `name`; the v1 auditor mistakenly requested
`condition`. The error is preserved in
`seed_robustness_extension_failure_20261016_084150_518354.json`.
## Current live recovery (2026-10-16 09:02 Asia/Shanghai)

The signed v2 recovery is now running hidden as PID **59896**. Do not start a
duplicate. Standalone external CPU `--preflight-only` passed (exit 0), including
the real seed42 deep audit, and independent code review passed. The actual
seed26/42 CPU regression passed 1,173,342 checks with zero errors.

- Runner: `review/complete_seed_robustness_v2.py`, SHA256
  `90412685fcffd0125af412c3457ffd6e1ddcefd184bb0256964adfb8c66056b5`.
- Auditor: `review/validate_three_seed_results_v2.py`, SHA256
  `6a7d903ec221201e9bfe7bbc4807222e4f764c7e815ad062dd500af37a209856`.
- Both files are frozen. Do not modify either while the job uses them.
- Logs: results root `robustness_extension_v2_stdout.log` and
  `robustness_extension_v2_stderr.log`.
- State: results root `extensions/three_seed_robustness_v2/status.json`.
- Scope: read-only reuse seed42; GPU work only for seed2026; final deep
  acceptance of all three seeds. Original localization/grid/complexity remain
  protected, and the v1 manifest/bindings/error remain immutable.
- Latest process references are in `process.json` under `extension_v2_*`.
- An external read-only process check confirmed PIDs41512 and67940 exited.
- Final report source is frozen as SHA256
  `ca198a98511fc999b26be5278da4d9955efb0bf40478f3b368ade5f21b07da13`.
  Captions and localization/difficulty/negative Markdown tables now distinguish
  true checkpoint seed and SHA prefix. Syntax, 27 caption paths, and table
  identity/value-preservation checks passed; see checkpoint_caption_change.json.
  This source has not yet regenerated the reports. No training/evaluation edits.
- The recurring follow-up remains ACTIVE and has been updated to this v2 state.

The remaining sections preserve the historical v1 failure and finalization plan.

Original v1 scripts, extension manifest, bindings and numerical files are kept.
The eval agent is preparing signed v2 scripts and an independently checked
migration, with a read-only CPU regression on actual seed26/42 outputs. Do not
resume v1 or overwrite its manifest. Seed2026 robustness is still pending.

Original extension details (historical, not currently running):

- Script: `review/complete_seed_robustness.py`.
- Auditor: `review/validate_three_seed_results.py`.
- Results: `D:/CodexExperiments/classification/20261014_tasks1245`.
- State: `extensions/three_seed_robustness/status.json` under that results root.
- Logs: `robustness_extension_stdout.log` and `robustness_extension_stderr.log`.
- Purpose: complete all 19 conditions plus the 40-image strong-arc diagnostic
  for new Spatial+Channel seeds 42 and 2026. Seed 26 already has them.
- The script checks checkpoint/data/source signatures, has an exclusive lock,
  preserves the original protocol and existing localization/threshold/complexity,
  and performs full three-seed numerical acceptance at the end.
- Do not start a duplicate or modify either bound review script while it runs.

After that process finishes successfully:

1. Inspect the extension's final numerical acceptance JSON; resolve real errors
   without bypassing signature checks. Original pipeline status=complete alone
   is insufficient because it only scheduled robustness for anchor seed 26.
2. `code/report_results.py` now contains reviewed reporting-only corrections
   (SHA256 b071fd3515a38764c69a297e2969157cb5e49aaab612eff82658d6233596e0ed).
   Original reporting source is saved as `report_results_before_finalization.py`.
   Training/model/data code remains unchanged.
3. Archive the old `reports` directory within this workspace after checking the
   resolved source/destination paths. Generate a fresh final `reports` directory
   with `code/report_results.py --results-root <results> --output-dir <reports>`.
   Use the installed classification Python and the original protocol file.
4. Require no read/render errors and full source coverage. Validate every final
   manifest file, its PNG DPI/size, SVG editable text, PDF embedded non-Type3
   fonts, and data CSV. Existing MiKTeX pdffonts is available; its cache has been
   initialized by an approved read-only invocation. Do not install extra packages.
5. Actually view every final color preview and grayscale plot against the eight
   visual QA checks, split among independent agents if useful. Save file hashes,
   findings and any corrected/re-rendered figures to `visual_review.json`.
   Preliminary review is not final acceptance. Fix layout problems in source,
   render again and read again (up to three rounds), never paint over plot data.
6. Preserve legacy/new and fixed-vortex/classifier-gated distinctions, local
   39-image/45-box scope, AI exploratory non-expert scene labels, unchanged
   train/validation split and skipped task 3. Do not claim serial superiority:
   the actual three-seed validation means favor the parallel arm.
7. Only after numerical and final report QA truly pass, notify the user with
   final report links and pause automation `ppcam-1-2-4-5` to avoid repeats.

The user explicitly reauthorized the every-30-minute follow-up after resuming
training. Its current status is ACTIVE; healthy unchanged checks remain quiet.
