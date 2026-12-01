import json, sys, collections
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path
p = Path(r"D:/success/data/真实图片与人工框_150张_20261111")
a = json.loads((p/"annotations.json").read_text(encoding="utf-8"))
print("note:", a.get("note"))
imgs = a["images"]
print("images:", type(imgs).__name__, len(imgs))
print("\n--- first record ---")
print(json.dumps(imgs[0], ensure_ascii=False, indent=2)[:2000])
print("\n--- keys across records ---")
c = collections.Counter()
for r in imgs: c.update(r.keys())
print(dict(c))
