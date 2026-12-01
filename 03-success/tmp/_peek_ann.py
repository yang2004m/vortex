import json, sys, collections
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path
p = Path(r"D:/success/data/真实图片与人工框_150张_20261111")
a = json.loads((p/"annotations.json").read_text(encoding="utf-8"))
print("type:", type(a).__name__)
if isinstance(a, dict):
    print("keys:", list(a.keys())[:20])
    # peek
    k = list(a.keys())[0]
    print("first key:", k)
    print(json.dumps(a[k], ensure_ascii=False, indent=2)[:1500])
elif isinstance(a, list):
    print("len:", len(a))
    print(json.dumps(a[0], ensure_ascii=False, indent=2)[:1500])
