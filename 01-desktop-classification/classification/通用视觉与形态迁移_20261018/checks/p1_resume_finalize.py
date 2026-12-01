"""Summarize existing independent P1 evidence without more training."""
import sys
from pathlib import Path
ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from collections import Counter
from runtime import read_json, atomic_json, sha256, utc_now

probe = read_json(ROOT / "checks/p1_resume_probe.json")
cpu = read_json(ROOT / "checks/p1_resume_spotcheck.json")
assert probe["status"] == cpu["status"] == "PASS"
assert probe["optimizer_updates"] == 4
assert all(sha256(ROOT / name) == digest for name, digest in probe["input_sha256"].items())
e = read_json(ROOT / "data/external_manifest.json")
a = read_json(ROOT / "data/aurora_manifest.json")
d = read_json(ROOT / "data/diagnostic_manifest.json")
counts = dict(Counter(v["domain"] for v in e["records"]))
overlap = len({v["sha256"] for v in a["records"]} & {v["sha256"] for g in d["groups"].values() for v in g})
assert counts == {"galaxy_zoo2": 32, "digital_typhoon": 31}
assert len(a["records"]) == 4380 and overlap == 0
assert all(v["original_split"] == "train" and "train" in Path(v["path"]).parts and v.get("boxes") is None and v.get("spatial_label") is None and not v.get("negative_group") for v in a["records"])
assert all(v.get("boxes") is None for v in e["records"])
result = {
    "gate": "P1", "status": "PASS", "created_utc": utc_now(),
    "scope": "Independent minimal longitudinal acceptance of frozen implementation; not formal training or final P2 acceptance.",
    "formal_training": False, "optimizer_updates": 4, "p0_p1_findings": [],
    "input_sha256": probe["input_sha256"], "input_snapshot_unchanged_after_acceptance": True,
    "commands": [{"command": probe["command"], "exitcode": 0}, {"command": cpu["command"], "exitcode": 0}],
    "read_only_inspections": ["protocol/model/losses/data_io/runtime/runner/evaluator and three manifests", "manifest counts and SHA intersection: python -B stdin, exit 0; earlier Unicode stdin path encoding failed exit 1 before any data read and was corrected using ASCII path discovery"],
    "actual_chain": {"device": probe["device"], "arm": "G1A1", "effective_batch": 4, "microbatch": 2, "aux_batch": 2, "amp": True, "steps": probe["steps"], "updates": "step1, step2, continuous step3, restored step3", "resume": probe["resume"], "checkpoint_path": "checks/p1_resume_step2.pt", "checkpoint_sha256": probe["checkpoint_sha256"]},
    "mechanism": {k: probe[k] for k in ("common_G0_G1_initial_sha256", "mask_before_branches", "A1_reconstruction_shared_gradient_l1", "encoder_bitwise_unchanged", "encoder_no_grad")},
    "cpu_spotcheck": {k: v for k,v in cpu.items() if k not in ("status", "command", "exitcode")},
    "data_and_source_review": {"public_counts": counts, "public_semantics": "63 unlabeled convenience images for reconstruction only; Galaxy Zoo2 public image archive and decoded Digital Typhoon brightness-temperature source; no spatial labels, no spiral-selected representativeness claim", "aurora_train_unlabeled_count": 4380, "aurora_spatial_labels_null_and_no_negative_markers": True, "diagnostic_counts": {k: len(v) for k,v in d["groups"].items()}, "diagnostic_positive_boxes": sum(len(v.get("boxes") or []) for v in d["groups"]["positive"]), "train_diagnostic_sha_overlap": overlap, "training_source": "run_experiment.step_once supervised_loss consumes synthetic_batch only; aurora/external enter masked reconstruction only; diagnostic_groups consumed by evaluation", "family_source": "training log_spiral; heldout_records arch_spiral; split/index namespaces differ and filter checks all target instance families", "coordinate_source": "evaluate.py continuous xyxy without +1, strict IoU > 0.5, native x/y dimensions restored separately; negative-only recall/F1 null", "residual_duplicate_risk": a["residual_risk"]},
    "auxiliary_author_evidence": {"checks/pipeline_smoke_mechanism.json": probe["input_sha256"]["checks/pipeline_smoke_mechanism.json"], "note": "Read as supporting evidence only; independent probe used actual fullbatch and real auxiliary records."},
    "not_covered_followup_P2": ["1500-step four-arm screen and pre-registered synthetic-validation candidate/confirmation decision", "full locked synthetic and historical-real diagnostic evaluation of frozen final arms", "independent P2 audit, color/grayscale visual inspection, export/font audits", "new-event expert localization and causal generic-pretraining advantage remain untested"],
    "writes": "Only checks/p1_resume_* and review/p1_acceptance.json/md; no source/config/data modification and no --bind/--run invocation."
}
atomic_json(ROOT / "review/p1_acceptance.json", result)
(ROOT / "review/p1_acceptance.md").write_text(
    "# P1 independent acceptance: PASS\n\n"
    "Executed the existing G1A1 step_once on RTX 2060 with effective batch 4, microbatch 2, AMP and both real auxiliary streams at step 2. Four optimizer updates total.\n\n"
    "Step losses: 7.9136521816 and 8.4013085626. Saved full optimizer/scaler/RNG at step 2; continuous and restored step 3 both produced loss 10.8373842239 and identical model/optimizer/scaler/RNG/sequence state. Both actual test commands exited 0.\n\n"
    "Masking before DINO/detail, nonzero finite reconstruction gradients into shared localization features, frozen encoder, strict reload, paired arm sampling, family holdout and metric/null rules passed. Public data comprise 32 Galaxy Zoo2 + 31 Digital Typhoon unlabeled images; all 4380 aurora inputs remain unlabeled train records; 39/40 diagnostics do not enter training and share zero exact-byte SHA values with train.\n\n"
    "Input SHA snapshot, command paths, gradients and numerical evidence are in p1_acceptance.json and checks/p1_resume_*.json. No P0/P1 blocker found; no formal training launched. P2, full evaluation and actual visual/export/font audits remain required.\n",
    encoding="utf-8")
print("P1 PASS: review/p1_acceptance.json and .md written")
