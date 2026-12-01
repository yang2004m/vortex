"""Read-only source audit plus isolated revision-safety checks. Never train."""
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from review_server import PILOT, ROOT, ReviewError, Store


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


raw = (PILOT / "geometry_manifest.json").read_bytes()
rows = json.loads(raw)["records"]
table = []
for family in sorted(set(r["curve_family"] for r in rows)):
    group = [r for r in rows if r["curve_family"] == family]
    table.append({"family": family, "n": len(group), "with_connected_tails": sum(bool(r["context_centerlines_xy"]) for r in group),
                  "with_diffuse_background_arcs": sum(bool(r.get("background_arc_centerlines_xy")) for r in group),
                  "mean_base_width": round(float(np.mean([r["parameters"]["base_width"] for r in group])), 3),
                  "mean_exposure_scale": round(float(np.mean([r["parameters"]["exposure_scale"] for r in group])), 3)})
write(ROOT / "generator_audit.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "pilot_manifest_sha256": hashlib.sha256(raw).hexdigest(),
      "table": table, "findings": ["Connected tails appear in 16/24 S samples and 0 in other families: a potential class cue, not a measured model effect.",
      "Diffuse background arcs appear in 75% of every family; this occurrence rate is balanced.",
      "Small-group exposure and width means differ; the next generator should match nuisance strata, not infer a trained-model effect from these means."],
      "next_generator_draft": {"status": "pending morphology feedback; not launched", "initial_clean_geometry_course": "disable connected tails for every family",
       "later_context_course": "balance context presence and appearance across shape and geometric-control classes; retain explicit local core boundaries",
       "photometry": "shared width/exposure/background strata across families; separate geometry identity from render seed",
       "independent_validation": "new geometry identities and held-out parameter combinations; pair views stay grouped",
       "human_decisions_required": ["accepted S bend types", "acceptable open-turn/spiral morphology", "local target boundary"]},
      "training_started": False, "model_forwards": 0, "GPU_calls": 0})

fixture = ROOT / "selftest" / "isolated_revision_safety"
fixture.mkdir(parents=True, exist_ok=False)
store = Store(PILOT, fixture, review_origin="automated_selftest_fixture_only")
rec = rows[0]
payload = {"manifest_sha256": store.manifest_sha, "base_revision": 0, "decision": "keep", "issues": [],
           "notes": "AUTOMATED SELFTEST, NOT A USER DECISION", "box_review": "acceptable", "suggested_bbox": rec["bbox_xyxy_continuous"]}
tests = []
def reject(name, p):
    try:
        store.save(rec["id"], p)
    except ReviewError:
        tests.append({"check": name, "status": "PASS"})
    else:
        raise AssertionError(name)

p = copy.deepcopy(payload)
p["decision"] = None
reject("no implied default decision", p)
p = copy.deepcopy(payload)
p["manifest_sha256"] = "wrong"
reject("dataset version binding", p)
p = copy.deepcopy(payload)
p["suggested_bbox"] = [-2, 1, 10, 12]
reject("reject outside-image coordinates", p)
saved = store.save(rec["id"], payload)
assert saved["revision"] == 1 and saved["review_origin"] == "automated_selftest_fixture_only"
tests.append({"check": "isolated durable save", "status": "PASS"})
reject("stale revision cannot overwrite", payload)
assert len(list((fixture / "reviews" / rec["id"]).glob("revision_*.json"))) == 1
assert (PILOT / "geometry_manifest.json").read_bytes() == raw
assert not list((ROOT / "reviews").glob("*/revision_*.json"))
write(ROOT / "preparation_receipt.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "checks": tests,
      "fixture_root": str(fixture), "real_user_review_count": 0, "pilot_manifest_unchanged": True,
      "training_started": False, "model_forwards": 0, "GPU_calls": 0})
print(json.dumps({"revision_safety_checks": len(tests), "checks": "PASS", "actual_user_decisions": 0, "source_modified": False}, ensure_ascii=False))
