"""Local experiment utilities; original inputs are never written."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import csv
import hashlib
import json
import os
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Refusing an empty manifest")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def event(kind, **fields):
    record = {"time": now(), "monotonic": time.monotonic(), "event": kind, **fields}
    with (ROOT / "results/events.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def verify_binding():
    binding = read_json(ROOT / "review/freeze.json")
    for item in binding["files"]:
        if sha(ROOT / item["path"]) != item["sha256"]:
            raise RuntimeError("Frozen input changed: " + item["path"])
    for row in read_csv(ROOT / "data/original_5475_manifest.csv"):
        if sha(row["source_path"]) != row["sha256"]:
            raise RuntimeError("Original image changed: " + row["source_id"])
    return binding
