import json, re
import numpy as np, pandas as pd
from pathlib import Path
W = Path(r"D:/success"); R = W/"AuroraEvidence-300"
man = json.loads((R/"data/manifest.json").read_text(encoding="utf-8"))
test = [r for x in man["test"] for r in x["regions"]]
print(f"TEST regions: {len(test)}\n")
for i, r in enumerate(test):
    print(f"[{i:2d}] {r['description']}")
print()
# how many of them mention vortex-ish vs plain-arc language?
kw = {"curl|curled|spiral|returning|return": 0, "arc|band|strand|ribbon": 0, "not|plain|smooth|ordinary": 0}
for r in test:
    t = r["description"].lower()
    for k in kw:
        if re.search(k, t): kw[k] += 1
print("keyword coverage over the 22 test descriptions:", kw)
print()
# text-text similarity: are the queries mutually redundant?
M = np.load(R/"results/description__description_matrix.npz", allow_pickle=True)
S = M["similarity"]
meta = pd.read_csv(R/"data/region_manifest.csv")
ti = np.flatnonzero(meta.split.to_numpy()=="test")
sub = S[np.ix_(ti,ti)]
off = sub[~np.eye(len(ti),dtype=bool)]
print(f"description-text pairwise cosine among the 22 test queries: mean={off.mean():.4f} min={off.min():.4f} max={off.max():.4f}")
# candidate pool: how much does text have to discriminate?
z = np.load(R/"cache"/"002__c_N20040224G023733.npz")
print(f"\ncandidate pool per image: {len(z['candidates'])} boxes, box area range "
      f"{(z['candidates'][:,2]-z['candidates'][:,0]).min():.3f}-{(z['candidates'][:,2]-z['candidates'][:,0]).max():.3f}")
