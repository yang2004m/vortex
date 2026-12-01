# PPCAM PREFLIGHT REPORT

Generated: 2026-07-14T01:42:35+08:00
Checked directory: `D:\Study\Elsevier\converted_latex`

## Summary

- FAIL: 0
- WARN: 3
- PASS: 27

## FAIL

- None.

## WARN

- **requested-preflight-script-missing** — D:\Study\Elsevier\preflight_ppcam.py does not exist; this local equivalent checker was used
- **local-compile** — no local latexmk/pdflatex/bibtex/tectonic found; static root checks passed but local compilation was not run
- **source-formula-consistency** — Word itself has four author-confirmation items: Eq. (2) unsqueeze semantics; Eq. (3) delta_c vs alpha_c; Eq. (10) element-wise prose vs matrix products; Eq. (13) dimension incompatibility. See FORMULA_AUDIT.md.

## PASS

- **required-files** — all seven required source/audit files exist
- **root-main.tex** — one documentclass and one complete document environment
- **braces-main.tex** — balanced
- **environments-main.tex** — balanced
- **root-supplementary.tex** — one documentclass and one complete document environment
- **braces-supplementary.tex** — balanced
- **environments-supplementary.tex** — balanced
- **title** — exact expected title
- **authors** — Qian Wang; Zhenpei Liu; Haonan Fang
- **sections** — 4 exact top-level sections in the required order
- **subsections** — 6 second-level sections
- **main-counts** — {'figures': 5, 'tables': 2, 'equations': 15}
- **supplement-counts** — {'figures': 1, 'tables': 1}
- **main-graphics** — all five PNG paths exist in the required order
- **supplement-graphics** — Fig. S1 PNG path exists
- **no-wmf-as-figure** — no WMF/EMF is used as a paper figure
- **labels-refs-main.tex** — 32 unique labels; all refs resolve
- **labels-refs-supplementary.tex** — 2 unique labels; all refs resolve
- **equation-numbering** — (1)-(10), counter jump, then (13)-(17); no manual tags
- **formula-transcription-markers** — all audited Word-derived formula markers are present
- **old-formula-symbols** — no superseded reconstructed symbols remain
- **table-I** — all five method rows and values match
- **table-II** — cross/check rows and values match
- **supplement-symbols-table** — S numbering, math symbols, and Table S1 values match
- **forbidden-residue** — no IEEE/TODO/placeholder/unresolved-error residue
- **bibliography** — 14 unique entries; all cite keys resolve; no unused entries
- **references-unchanged** — SHA-256 5301A979F2D19A17C361161037D3314DDE4FB38CE7E11206A5EB56A73798F8B4

## Scope note

This report is a deterministic static audit. It does not silently repair formulas and does not treat the Word source's mathematical inconsistencies as conversion failures. Those items remain explicitly flagged for author confirmation.
