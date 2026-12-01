### fig01_core — Core configuration comparison

150 positives and204 negatives. Points show seeds26/27/28; black marks show mean±sample SD (n=3). Classification uses logit≥0; localization uses fixed objectness≥0.3 and IoU≥0.5 without classification gating.

### fig02_all35 — All-configuration overview

Fixed-final checkpoints on the same354 images. Three seeds per row; errors denote sample SD. CLASS0 has an untrained classifier. Sorting is descriptive and does not select a checkpoint or threshold.

### fig03_confusion — Core classification confusion matrices

Confusion-matrix counts are averaged across three seed runs, with sample SD. Color encodes the within-true-class percentage. Seed repeats are not counted as additional independent images.

### fig04_iou_ecdf — Positive-image IoU distribution

Only150 positive images; empty predictions receive IoU0. A lower curve means fewer samples at or below a given IoU. Empirical CDFs are calculated separately per seed and averaged;450 repeated observations are not450 independent images.

### fig05_ablation_delta — Paired mechanism-ablation differences

Prespecified mechanism configurations are paired with B11 at seeds26/27/28. Differences are in percentage points; errors show sample SD of three paired differences, not confidence intervals or evidence of statistical significance/causality.