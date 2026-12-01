# P1 independent acceptance: PASS

Executed the existing G1A1 step_once on RTX 2060 with effective batch 4, microbatch 2, AMP and both real auxiliary streams at step 2. Four optimizer updates total.

Step losses: 7.9136521816 and 8.4013085626. Saved full optimizer/scaler/RNG at step 2; continuous and restored step 3 both produced loss 10.8373842239 and identical model/optimizer/scaler/RNG/sequence state. Both actual test commands exited 0.

Masking before DINO/detail, nonzero finite reconstruction gradients into shared localization features, frozen encoder, strict reload, paired arm sampling, family holdout and metric/null rules passed. Public data comprise 32 Galaxy Zoo2 + 31 Digital Typhoon unlabeled images; all 4380 aurora inputs remain unlabeled train records; 39/40 diagnostics do not enter training and share zero exact-byte SHA values with train.

Input SHA snapshot, command paths, gradients and numerical evidence are in p1_acceptance.json and checks/p1_resume_*.json. No P0/P1 blocker found; no formal training launched. P2, full evaluation and actual visual/export/font audits remain required.
