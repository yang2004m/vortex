import sys, json, collections
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
from pathlib import Path

W = Path(r"D:/success"); R = W/"AuroraEvidence-300"
meta = pd.read_csv(R/"data/region_manifest.csv")
print("columns:", list(meta.columns)[:12])
S = np.load(R/"results/crop_visual__description_matrix.npz", allow_pickle=True)["similarity"]
T = np.load(R/"results/description__description_matrix.npz", allow_pickle=True)["similarity"]

# pick the training subset and group regions by image
img_col = "image" if "image" in meta.columns else meta.columns[0]
tri = np.flatnonzero(meta.split.to_numpy()=="train")
sub = meta.iloc[tri].reset_index(drop=True)
sub["row"] = tri
groups = sub.groupby(img_col)
multi = [(name, g["row"].tolist()) for name, g in groups if len(g)==2]
print(f"\nimages with exactly 2 regions in train: {len(multi)}")

# 1) does text of two co-image regions resemble each other more than random pairs?
within, between = [], []
rng = np.random.default_rng(0)
for _name, (i,j) in multi:
    within.append(T[i,j])
    k = rng.choice([r for r in tri if r not in (i,j)])
    between.append(T[i,k])
within, between = np.array(within), np.array(between)
print(f"\n[text-text]  within-image pairs: mean={within.mean():.4f}")
print(f"             random pairs      : mean={between.mean():.4f}  (diff {within.mean()-between.mean():+.4f})")

# 2) the decisive one: does a region's text match ITS crop better than the sibling crop?
win = 0; tot = 0; margins = []
for _name, (i,j) in multi:
    own = S[i,i]; sib = S[i,j]      # text_i vs crop_i  and  vs crop_j (same image)
    tot += 1
    win += int(own > sib)
    margins.append(own - sib)
margins = np.array(margins)
print(f"\n[crop-vs-description] same image, 2 regions:")
print(f"  text matches its OWN crop better than the sibling crop: {win}/{tot} = {win/tot*100:.1f}%")
print(f"  margin (own - sibling) mean={margins.mean():+.4f}  median={np.median(margins):+.4f}  "
      f"positive share={np.mean(margins>0)*100:.1f}%")
# if text were random, these would be ~50%
from math import sqrt
p = win/tot; se = sqrt(p*(1-p)/tot)
print(f"  binomial 95% CI: {p-1.96*se:.3f} .. {p+1.96*se:.3f}   (chance = 0.500)")

# 3) control: does the CROP alone discriminate the two regions? (upper bound of what vision provides)
winv = 0; mv = []
for _name, (i,j) in multi:
    own = S[i,i]; sib = S[j,i]
    winv += int(own > sib); mv.append(own - sib)
print(f"\n[control] crop_i matches text_i better than crop_j does: {winv}/{tot} = {winv/tot*100:.1f}%  "
      f"mean margin {np.mean(mv):+.4f}")
