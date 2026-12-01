"""Read-only planning audit. Exports aggregate facts, not a training dataset."""
import collections
import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent
RESEARCH = OUT.parent
BASE = Path("D:/classification/MD知识单组B1200步实验_20261026")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(path):
    value = read(path)
    return value.get("records", value) if isinstance(value, dict) else value


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ro_sql(path, query):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        conn.execute("PRAGMA query_only=ON")
        values = []
        for row in conn.execute(query).fetchall():
            value = json.loads(row[0])
            if len(row) > 1:
                value["_image_id_from_db"] = row[1]
            values.append(value)
        return values


train_path = BASE / "data/train.json"
dev_path = BASE / "data/development_labels.json"
train, dev = records(train_path), records(dev_path)
reason_manifest_path = Path("D:/classification/框与理由标注_20261026/data/manifest.json")
reason_manifest = records(reason_manifest_path)
db321 = Path("D:/classification/双模型人工审核标注_20261024/state/annotations.sqlite3")
db29 = Path("D:/classification/框与理由标注_20261026/state/annotations.sqlite3")
accepted = ro_sql(db321, "SELECT r.annotation_json FROM revisions r JOIN current c ON r.image_id=c.image_id AND r.revision=c.revision")
reasons = ro_sql(db29, "SELECT r.payload,r.image_id FROM revisions r JOIN (SELECT annotator,image_id,MAX(revision) AS rev FROM revisions GROUP BY annotator,image_id) m ON r.annotator=m.annotator AND r.image_id=m.image_id AND r.revision=m.rev")
train_sha = {r["sha256"] for r in train}
dev_sha = {r["sha256"] for r in dev}
reason_ids = {r["_image_id_from_db"] for r in reasons}
reason_sha = {r["sha256"] for r in reason_manifest if r["id"] in reason_ids}
assert len(reason_ids) == len(reason_sha)
all321_sha = train_sha | dev_sha
pred_root = BASE / "results/predictions/step_1200/B_knowledge"
preds = {r["id"]: r for p in pred_root.glob("*.json") if "parsed" in (r := read(p))}
joint = collections.Counter((len(r["boxes"]), len(preds[r["id"]]["parsed"]["boxes"])) for r in dev)
dates_train = {d for r in train for d in r.get("dates", [])}
dates_dev = {d for r in dev for d in r.get("dates", [])}
assert len(train_sha & dev_sha) == 0
assert len(accepted) == len(all321_sha)

result = {
    "audited_at_utc": datetime.now(timezone.utc).isoformat(),
    "scope": "read-only source queries and aggregate planning facts; no annotation changes, dataset creation, model forwards or training",
    "accepted_source": {"records": len(accepted), "statuses": dict(collections.Counter(r.get("status") for r in accepted)), "boxes": sum(len(r.get("boxes", [])) for r in accepted), "exhaustive_completeness": "not established; user explicitly reported missing annotations"},
    "reason_source": {"latest_annotator_image_records": len(reasons), "statuses": dict(collections.Counter(r.get("status") for r in reasons)), "manifest_pool_images": len(reason_manifest), "actually_annotated_unique_images": len(reason_sha), "overlap_with_321_by_exact_sha": len(reason_sha & all321_sha), "overlap_with_B_train_by_exact_sha": len(reason_sha & train_sha), "overlap_with_B_dev_by_exact_sha": len(reason_sha & dev_sha), "region_decisions": dict(collections.Counter(region.get("judgment") for r in reasons for region in r.get("regions", [])))},
    "historical_B": {"train_images": len(train), "dev_images": len(dev), "train_sha_dev_intersection": len(train_sha & dev_sha), "train_dates": len(dates_train), "dev_dates": len(dates_dev), "date_intersection": len(dates_train & dates_dev), "reference_prediction_count_joint": [{"reference_boxes": k[0], "predicted_boxes": k[1], "images": n} for k, n in sorted(joint.items())], "prediction_files": len(preds), "predicted_boxes": sum(len(r["parsed"]["boxes"]) for r in preds.values()), "note": "reference counts may be incomplete; count discrepancies are review signals, not automatically TP/FP/FN"},
    "proposal_implications": ["Reason manifest must not be counted as 29 independent new images in addition to 321 without SHA audit", "Historical 46-image dev is not an untouched test", "Fresh blind event-level evaluation must be sourced and fully annotated before confirmatory localization F1", "No missing region may be converted into a negative target by absence alone"],
    "source_json_sha256": {str(p): sha(p) for p in [train_path, dev_path, reason_manifest_path, RESEARCH / "verified_local_facts.json", RESEARCH / "revision_evidence/descriptive_diagnostics.json"]},
    "sqlite_snapshot_scope": "transactional SELECT through read-only URI; database itself not copied or modified; hashed canonical SELECT content below",
    "sqlite_query_content_sha256": {str(db321): hashlib.sha256(json.dumps(accepted, ensure_ascii=False, sort_keys=True).encode()).hexdigest(), str(db29): hashlib.sha256(json.dumps(reasons, ensure_ascii=False, sort_keys=True).encode()).hexdigest()},
    "new_model_forwards": 0,
    "new_optimization_steps": 0,
    "real_annotation_changes": 0,
}
(OUT / "readiness_facts.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
