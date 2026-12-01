# P1 independent contract review (pending final acceptance)

Review date: 2026-10-17. This record is preliminary. It does not authorize a
production freeze, and `p1_acceptance.json` has intentionally not been issued.

## Reviewed scope

Eight PPCAM incremental weak-supervision adaptations: baseline, highres,
dsconv, c4, graph, ridge_bce, cldice and dino. These are not reproductions of
original HRNet/DSCNet/Relationformer. Ridge pseudo-labels describe bright arcs,
not human vortex masks. The public frozen teacher is DINOv2 ViT-S/14; no
DINOv3 performance comparison is supported.

The original 4380/1095 classification split remains intact by authorization.
The 39 historical localization images and 45 boxes are previously observed
internal diagnostics. The fixed date-modulo split is development 27 images /
32 boxes and confirmation 12 images / 13 boxes; it is not an independent blind
or external test. A read-only image-SHA audit found zero overlap between the
1095 classification validation images and the 12 localization confirmation
images. Input preparation only hashes confirmation pixels; it does not decode
them. Normal screen/source localization inference filters out confirmation
records before pixel decoding and writes withheld confirmation/all metrics.

## Executed evidence

- `checks/p1_cpu_probe.json`: 46 initial CPU unit tests passed; additionally all
  eight tiny-source models passed shared initialization, exact zero-residual
  equivalence, active/disabled native-map paths, finite/nonzero gradients and
  strict complete checkpoint roundtrip. A real epoch-96 source checkpoint and
  a real training image produced bitwise-equal CPU logits and all four native
  and resized maps. All eight optimizer groups partition original vs `morph_`
  parameters exactly, retain the declared 10:1 LR multiplier, and reach the
  12-epoch fixed cosine endpoint. Three seeds and three epochs have paired
  full-order / augmentation signatures and isolated transform RNG.
- `checks/p1_transaction_probe.json`: the real `train_arm` code was exercised
  with a tiny synthetic CPU model and synthetic 4380/1095 records (two cheap
  synthetic epochs, not a scientific training run). An injected crash after
  the first latest-journal commit and before the best-checkpoint commit was
  recovered. The interrupted old best was preserved and repaired. Resumed
  model/optimizer/scheduler/scaler/RNG/best-snapshot states were bitwise equal
  to uninterrupted execution. Re-entering a completed run validated hashes
  and did not take another optimizer step. Every output is under `checks/`.
- The standalone real highres CUDA replay probe is prepared as
  `review/p1_resume_probe.py`; execution awaits the root's device release.

The CPU weighted-microbatch test checks a five-sample unequal partial batch
against the full weighted cross-entropy objective. Auxiliary losses are
sample-weighted. Overflow replay restores the stochastic forward stream,
skips the bad optimizer step, updates the scale, and retries with cleared
gradients. Existing GroupNorm-only added modules do not carry mutable running
statistics that would need an extra overflow rollback.

Selection uses development M3_PSA_x_SAF ungated F1 / TP, the separate shared
negative FP/image guardrail, then parameter count / arm name. It does not rank
classification validation scores, final checkpoint variants, confirmation
scores or diagnostic alpha. Highres is compared to baseline; structural
candidates are compared to both baseline/highres. No qualifying candidate
selects exactly one predeclared development-best unqualified adaptation.
At most two candidates plus baseline/highres receive seeds 26/42; at most 192
arm-epochs are planned. There is no third search round. Checkpoints for
localization are fixed final epoch 12; best classification includes epoch 0
and is a secondary report only.

## Findings sent to the root for implementation before freeze

1. Mechanism-stage evaluator sealing must bind the locked diagnostic arm,
   seed 2026, locked screen checkpoint SHA, fixed allowed alpha set and the
   equality of the stage's alpha label with its actual strength override.
   The initial evaluator checked only the diagnostic arm. For example,
   `confirmation_policy(root, 'mechanism_alpha_0p25', 'highres', 42, SHA_B)`
   returned open for a locked diagnostic highres at SHA_A. The pipeline's own
   current call sites were correct, but the public evaluator/CLI boundary
   allowed unintended confirmation inference.
2. Classification predictions and their seal were replaced in two commits;
   a crash between them caused a permanent hash mismatch on resume. Map
   caches were committed as NPZ, metadata and index separately; interrupted
   or unindexed pairs were rejected without a recovery path. Add transaction
   recovery while retaining tamper rejection, with commit-boundary tests.
3. Root GPU smoke reported the initial strict-deterministic DSConv CUDA
   cumsum/grid-sample path failed after baseline/highres passed. Structure
   implementation is being repaired and must receive new CUDA evidence.

## Remaining P1 gates

Re-run affected CPU tests after all fixes. Inspect successful eight-arm real
CUDA smoke, strict checkpoint roundtrips, teacher provenance and finite
gradients. Inspect actual minimal report render/export self-checks. Recheck
all frozen source/asset/data/source-checkpoint identities after they become
stable. Only then issue `review/p1_acceptance.json` with exact current source
and asset maps plus evidence paths and file SHA256s.

## Final acceptance addendum

All listed findings are resolved. Final independent CPU execution passed62 tests, including mixed empty/valid clDice effective-batch loss/gradient/update equivalence. Evaluation stage/strength/seed/weight sealing and signed transaction recovery passed20 tests with18 injected commit interruptions and6 tamper cases. The eight real CUDA arms passed at batch8/micro4; the two auxiliary arms were rerun after their normalization fix. The real highres AMP checkpoint replay passed all bitwise state/output checks; its highres code path was unchanged by the later ridge/clDice-only normalization fix. Four raw/flow figures were rendered/exported;12 main files,8 previews, source tables and checksums were independently verified. Full result figures and final actual visual/P2 review remain post-training gates. The final source and asset identities are recorded in p1_acceptance.json.
