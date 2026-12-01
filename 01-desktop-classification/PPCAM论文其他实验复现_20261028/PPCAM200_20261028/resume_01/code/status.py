"""Read append-only progress without opening a checkpoint being written."""
import json
from common import ROOT, now, read_json


def get_status():
    path = ROOT / "results/events.jsonl"
    last, epoch, start = None, None, None
    counts = {"batch_start": 0, "batch_complete": 0, "updated": 0, "AMP_skips": 0}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue  # Only ignore a currently incomplete appended line.
                last = item
                kind = item.get("event")
                if kind in counts:
                    counts[kind] += 1
                if kind in ("run_start", "resume_start"):
                    start = item
                if kind == "epoch_complete":
                    epoch = item
                if kind == "batch_complete":
                    counts["updated" if item["updated"] else "AMP_skips"] += 1
    result = {"read_at": now(), "run_started": start, "counts": counts,
              "last_event": last, "last_completed_epoch": epoch}
    for name in ("worker_exit", "audit_exit", "supervisor_exit"):
        p = ROOT / ("review/" + name + ".json")
        result[name] = read_json(p) if p.exists() else None
    return result


if __name__ == "__main__":
    print(json.dumps(get_status(), ensure_ascii=False, indent=2), flush=True)
