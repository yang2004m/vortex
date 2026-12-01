"""Bounded CPU P1 sampling and metric spotchecks; no optimizer or inference."""
import sys
from pathlib import Path
ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import torch
from runtime import read_json, atomic_json
from data_io import records_from_manifest, synthetic_batch, batch_digest, auxiliary_batch, synthetic_auxiliary
from evaluate import eval_predictions, box_iou_matrix, _record_ground_truth

torch.set_num_threads(4)
p = read_json(ROOT / "protocol.json"); t = p["training"]; seed = p["seed"]
observed = read_json(ROOT / "checks/p1_resume_probe.json")
out = {"status": "PASS", "optimizer_updates": 0, "command": f'"{sys.executable}" -B "{__file__}"', "exitcode": 0}
paired = {}
for arm in p["arms"]:
    paired[arm["name"]] = [batch_digest(synthetic_batch(i, 4, seed)) for i in (1, 2)]
assert all(v == paired["G1A1"] for v in paired.values())
assert paired["G1A1"] == [s["sequence"]["detection_batch_sha256"] for s in observed["steps"]]
out["paired_detection_digest_by_arm"] = paired
out["family_spotcheck"] = {}
for split, family in (("train", "log_spiral"), ("validation", "arch_spiral"), ("test_locked", "arch_spiral")):
    batch = synthetic_batch(1, 4, seed, split, family)
    actual = sorted({v["family"] for meta in batch["meta"] for v in meta["instances"] if v["is_target"]})
    assert set(actual).issubset({family})
    out["family_spotcheck"][split] = {"requested": family, "observed_target_families": actual, "raw_indices": [v["raw_index"] for v in batch["meta"]]}
aurora = records_from_manifest(ROOT, "data/aurora_manifest.json")
a1 = auxiliary_batch(aurora, 1, 2, seed, t["mask_fraction"], "domain_sampling", "domain_mask")
a0 = synthetic_auxiliary(1, 2, seed, t["mask_fraction"])
assert torch.equal(a1[2], a0[2]) and a1[3]["mask_sha256"] == a0[3]["mask_sha256"]
out["A0_A1_domain_mask_paired_sha256"] = a1[3]["mask_sha256"]
neg = eval_predictions([[dict(x1=0,y1=0,x2=1,y2=1,score=.9)]], [[]])
assert neg["FP"] == 1 and neg["recall"] is None and neg["f1"] is None
out["negative_only"] = {k: neg[k] for k in ("TP", "FP", "FN", "recall", "f1")}
assert _record_ground_truth({"boxes": None})[0] is None
assert _record_ground_truth({"boxes": []})[0] is None
assert _record_ground_truth({"boxes": [], "negative_group": True})[0] == []
half = eval_predictions([[dict(x1=0,y1=0,x2=1,y2=2,score=.9)]], [[[0,0,2,2]]])
assert box_iou_matrix([[0,0,1,2]], [[0,0,2,2]])[0,0] == .5 and half["TP"] == 0
out["coordinate_and_label_rules"] = {"continuous_xyxy_no_plus_one_exact_half_unmatched": True, "unlabeled_and_empty_without_negative_marker_remain_unannotated": True}
atomic_json(ROOT / "checks/p1_resume_spotcheck.json", out)
print(out)
