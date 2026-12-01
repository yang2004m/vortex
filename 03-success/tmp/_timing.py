import json
from pathlib import Path
W = Path(r"D:/success")
def get(root, v, seed=0):
    p = root/f"results/{v}_seed{seed}.json"
    if not p.exists(): return None
    j = json.loads(p.read_text(encoding="utf-8"))
    return j.get("seconds"), j.get("best_epoch"), len(j.get("history", []))

print("== original 100 (40 ep, 640 updates, 8 val evals) ==")
for v in ["full","no_spatial","no_localizer","no_crop"]:
    print(f"  {v:<14}", get(W/"AuroraEvidence-100", v))
print("== original 300 (40 ep, 1920 updates, 8 val evals) ==")
for v in ["full","no_spatial","no_localizer","no_crop"]:
    print(f"  {v:<14}", get(W/"AuroraEvidence-300", v))
print("== L120-100 (120 ep, 1920 updates, 25 val evals) ==")
for v in ["full","no_description","no_explanation","no_crop","no_spatial","no_text","cosine_head","no_localizer"]:
    print(f"  {v:<14}", get(W/"AuroraEvidence-L120-100", v))

print()
print("== timing model: t = load + a*updates + b*val_evals ==")
# two equations from 100-image schedule (same data size, same per-update cost)
t40, _, _ = get(W/"AuroraEvidence-100","full")
t120, _, _ = get(W/"AuroraEvidence-L120-100","full")
import numpy as np
# 640u + 8v vs 1920u + 25v ; assume load ~0
A = np.array([[640,8],[1920,25]],float); b = np.array([t40,t120],float)
a,bb = np.linalg.solve(A,b)
print(f"  100-image fit: {a*1000:.2f} ms/update + {bb*1000:.2f} ms/val-eval  (t40={t40:.1f}s, t120={t120:.1f}s)")
print(f"  -> training share at 120ep = {a*1920/(a*1920+bb*25)*100:.0f}%, validation share = {bb*25/(a*1920+bb*25)*100:.0f}%")
print(f"  -> per-epoch cost at 100 images = {a*16*1000:.0f} ms train + {bb*(25/120)*1000:.0f} ms val amortised")
