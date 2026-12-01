import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path
W = Path(r"D:/success")
ov = json.loads((W/"AuroraEvidence-300/results/historical_annotation_overlap.json").read_text(encoding="utf-8"))
m = {}
for split in ov:
    for e in ov[split]:
        m[e["historical_positive_id"]] = (split, e["image"])
man = json.loads((W/"AuroraEvidence-300/data/manifest.json").read_text(encoding="utf-8"))
by_img = {}
for split in man:
    for x in man[split]:
        by_img[x["id"]] = x

picks = json.loads((W/"tmp/crops_vn2/picks.json").read_text(encoding="utf-8"))
print("pos_id                          -> dataset image / region description")
for r in picks:
    pid = r["pos_id"]
    hit = m.get(pid)
    if not hit:
        print(f"{pid:<32} -> (not in overlap map)")
        continue
    split, img = hit
    x = by_img.get(img)
    if not x:
        print(f"{pid:<32} -> {img} (image not in manifest)")
        continue
    print(f"{pid:<32} -> {img}  [{split}, {len(x['regions'])} region(s)]")
    for reg in x["regions"]:
        print(f"      desc: {reg['description']}")
        if reg.get("explanation"):
            print(f"      expl: {reg['explanation'][:150]}")
