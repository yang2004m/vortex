import json, sys, collections
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path
import numpy as np
p = Path(r"D:/success/data/真实图片与人工框_150张_20261111")
imgs = json.loads((p/"annotations.json").read_text(encoding="utf-8"))["images"]

print("label distribution:", dict(collections.Counter(r["label"] for r in imgs)))
print("batch distribution:", dict(collections.Counter(r["batch"] for r in imgs)))
print("morphology_label:", dict(collections.Counter(str(r["morphology_label"]) for r in imgs)))
print("sizes:", dict(collections.Counter((r["width"], r["height"]) for r in imgs)))
print("human_confirmed:", dict(collections.Counter(r["human_confirmed"] for r in imgs)))

for lab in (1, 0):
    rs = [r for r in imgs if r["label"] == lab]
    if not rs:
        print(f"\nlabel={lab}: NONE"); continue
    w = np.array([b[2]-b[0] for b in (r["box_xyxy"] for r in rs)])
    h = np.array([b[3]-b[1] for b in (r["box_xyxy"] for r in rs)])
    print(f"\nlabel={lab}: n={len(rs)}  box w {w.min():.0f}-{w.max():.0f} (median {np.median(w):.0f})"
          f"  h {h.min():.0f}-{h.max():.0f} (median {np.median(h):.0f})")
    print("  ids:", [r["image_id"] for r in rs][:12])
