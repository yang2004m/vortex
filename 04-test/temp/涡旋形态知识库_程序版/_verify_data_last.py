"""检查 data_last 的路径是否全部落在库内且存在。"""
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data_last"


def load(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def walk(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from walk(item)


files = ["regions.jsonl", "reviews.jsonl", "split.jsonl", "file_manifest.jsonl",
         "embedding/train_embedding.jsonl", "embedding/val_embedding.jsonl",
         "embedding/test_embedding.jsonl"]
counts, missing = {}, []
for name in files:
    rows = load(OUT / name)
    counts[name] = len(rows)
    for row in rows:
        for text in walk(row):
            if text.startswith(("images/", "negative_crops/")):
                if not (OUT / text).is_file():
                    missing.append((name, text))

html = (OUT / "查看逐图说明.html").read_text("utf-8")
cards = json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>', html, re.S).group(1))
bad_cards = [c for c in cards if not (OUT / c["crop"]).is_file() or not (OUT / c["image"]).is_file()]
size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
print(json.dumps({
    "counts": counts,
    "missing_paths": len(missing),
    "missing_sample": missing[:5],
    "gallery_cards": len(cards),
    "gallery_bad": len(bad_cards),
    "size_mb": round(size / 1048576, 1),
    "files": sum(1 for p in OUT.rglob("*") if p.is_file()),
}, ensure_ascii=False))
