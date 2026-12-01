# Independent engineering review

PASS for frozen engineering interfaces and the explicitly authorized legacy39 date-grouped CV. This is not a claim that real training completed or transfer improved.

Independent reruns: 14 engine tests and 15 CV tests passed. CPU detector smoke used three synthetic objects for one update; DINO stayed identical, trainable weights changed, and strict reload passed. No real-image update was performed by this reviewer. Read-only CV inspection verified 39 images, 45 unchanged historical boxes, 28 filename dates, and held-out fold sizes13/12/14 with15 boxes each.

Static review confirmed fixed source initialization per fold/seed/arm, paired stateless sampling, full-batch microbatch normalization, persisted AdamW and RNG restoration, immutable input/checkpoint/evaluation signatures, both finals locked before per-job held-out inference, fixed final step/thresholds, native-coordinate outputs, absolute scores, threshold-before candidates, strict one-to-one IoU matching, pooled F1 and null F1 for GT-negative-only sets. CV aggregation validates exactly39 OOF records per seed/arm and exports234 source rows.

Resolved before signing: saves after formal binding, completed curve-only records treated as negatives, and unreadable authorization. Four binding markers were tested against an existing ReviewStore and rejected with HTTP409; actual annotations stayed unchanged. The48-image queue remains unreviewed and its formal loader refuses it.

No remaining P0/P1 within this engineering scope. CPU/synthetic smoke does not establish CUDA long-run capacity or transfer effectiveness. Lightweight fixtures test optimizer/RNG resume; full detector interrupted resume was not run. Historical positives lack negative-image specificity, dates are temporal proxies, historical workflow exposure remains, and seed SD describes fine-tuning variation from shared source weights. Actual human label quality and browser drawing were not verified. Optional curves are not real geometric supervision. JSON receipts contain absolute input paths, SHA256 signatures, commands, and complete limitations. Later file changes invalidate acceptance.
