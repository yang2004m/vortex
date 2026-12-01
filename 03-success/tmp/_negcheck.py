import sys, collections
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path
from PIL import Image
import numpy as np

P = Path(r"D:/success/data/0")
fs = sorted(P.glob("*.jpg"))
print("count:", len(fs))
sizes = collections.Counter()
stats = []
for f in fs:
    im = Image.open(f)
    sizes[im.size] += 1
    a = np.asarray(im.convert("L")).astype(float)
    stats.append((f.name, im.size, a.mean(), a.max(), (a>=254).mean()))
print("sizes:", dict(sizes))
m = np.array([s[2] for s in stats])
print(f"mean brightness: min={m.min():.1f} median={np.median(m):.1f} max={m.max():.1f}")
sat = np.array([s[4] for s in stats])
print(f"fraction of saturated pixels: median={np.median(sat)*100:.2f}%  max={sat.max()*100:.1f}%")
print("\nsample names:", [s[0] for s in stats[:8]])
# make a contact sheet of 6 evenly spaced negatives
idx = np.linspace(0, len(fs)-1, 6).astype(int)
S=140; pad=8
M = Image.new("L",(6*S+7*pad, S+2*pad),255)
for i,j in enumerate(idx):
    im = Image.open(fs[j]).convert("L").resize((S,S), Image.BICUBIC)
    M.paste(im,(pad+i*(S+pad), pad))
M.save(r"D:/success/tmp/_neg_samples.png")
print("saved D:/success/tmp/_neg_samples.png  (6 evenly spaced class-0 frames)")
