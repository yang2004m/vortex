import json
import re
import sys
import zipfile
from pathlib import Path

root = Path(sys.argv[1])
zip_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None

files = ["regions.jsonl", "reviews.jsonl", "split.jsonl", "file_manifest.jsonl",
         "embedding/train_embedding.jsonl", "embedding/val_embedding.jsonl",
         "embedding/test_embedding.jsonl"]


def walk(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from walk(item)


missing = 0
counts = {}
for name in files:
    rows = [json.loads(line) for line in (root / name).read_text("utf-8").splitlines() if line.strip()]
    counts[name] = len(rows)
    for row in rows:
        for text in walk(row):
            if text.startswith(("images/", "negative_crops/")) and not (root / text).is_file():
                missing += 1

html = (root / "查看逐图说明.html").read_text("utf-8")
cards = json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>', html, re.S).group(1))
bad = sum(1 for c in cards if not (root / c["crop"]).is_file() or not (root / c["image"]).is_file())
result = {"root": str(root), "counts": counts, "missing": missing, "cards": len(cards), "bad_cards": bad}
if zip_path and zip_path.is_file():
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        broken = archive.testzip()
    result["zip_entries"] = len(names)
    result["zip_broken"] = broken
print(json.dumps(result, ensure_ascii=False))
