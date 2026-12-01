"""Record the completed static second review; do not rerun evaluations."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path.cwd()
paths = ["review/p2_evaluation_audit.json", "review/p2_evaluation_audit.py", "protocol.json",
         "review/report_contract.md", "code/evaluate.py", "code/run_experiment.py", "code/report.py",
         "code/model.py", "results/selection.json", "results/screen_model_lock.json"]
digests = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}
assert digests[paths[0]] == "4a69e4d9b361af42eb1f979cee6c739dcf7e4e6523c5b798e42d9e49e4888ab2"
audit = json.loads((root / paths[0]).read_text(encoding="utf-8"))
assert audit["status"] == "PASS" and audit["exitcode"] == 0
original = {name.replace("\\", "/"): value for name, value in audit["input_sha256"].items()}
for name in paths[2:]:
    assert digests[name] == original[name], name
assert digests[paths[1]] == audit["script_sha256"]
result = {
    "status": "PASS", "created_utc": datetime.now(timezone.utc).isoformat(),
    "scope": "Static second review supplement only; original 48-JSON audit preserved",
    "static_reviewer": "/root/transfer_p2_evaluation/audit_script_review",
    "p0_p1_findings": [],
    "reviewed": ["Independent maximum-cardinality then maximum-total-IoU DP", "Manifest/provenance and exact CSV checks",
                 "Negative/empty null metrics and unannotated exclusion", "Selection restricted to synthetic validation at t=0.3"],
    "reviewer_conclusion": "No P0/P1 omission or false rejection of the fixed pipeline identified.",
    "original_audit_unchanged": True, "official_evaluation_records_recomputed": 0,
    "gpu_used": False, "historical_scores_read_by_static_reviewer": False,
    "command": f'"{sys.executable}" -B review/p2_evaluation_supplement.py', "exitcode": 0,
    "input_sha256": digests,
}
target = root / "review/p2_evaluation_supplement.json"
target.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
print(json.dumps({"status": "PASS", "output": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}, ensure_ascii=True))
