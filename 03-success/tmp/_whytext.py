import json, collections
import numpy as np, pandas as pd
from pathlib import Path

W = Path(r"D:/success")
R = W/"AuroraEvidence-300"
man = json.loads((R/"data/manifest.json").read_text(encoding="utf-8"))
rows = [(x["split"], x["day"], r) for x in man["train"] for r in x["regions"]]
df = pd.DataFrame([dict(split=s, day=d, desc=r["description"], expl=r["explanation"],
                        raw=r["explanation_raw"]) for s,d,r in rows])
print("regions:", len(df), " train:", (df.split=="train").sum())
print()
for col in ["desc","expl","raw"]:
    u = df[col].nunique()
    c = collections.Counter(df[col]).most_common(3)
    print(f"{col:6} unique={u:4d}/{len(df)}   top3 counts={[n for _,n in c]}")
    print(f"        top1 text = {c[0][0][:95]!r}")
print()
tr = df[df.split=="train"]
print("TRAIN subset")
for col in ["desc","expl"]:
    u = tr[col].nunique()
    print(f"  {col:5} unique={u:4d}/{len(tr)}  ({100*u/len(tr):.1f}%)")
print()

# how much does the class-verdict stripping remove?
import re
def verdicts(t):
    return len(re.findall(r"\bvortex\b|non[- ]vortex|\btrue\b|\bfalse\b|prediction|judg(?:e)?ment|selected|cho(?:ose|sen)", t, re.I))
df["raw_verdict_hits"] = df.raw.apply(verdicts)
print(f"raw explanations containing a verdict word: {(df.raw_verdict_hits>0).sum()}/{len(df)} "
      f"({100*(df.raw_verdict_hits>0).mean():.1f}%)")
print(f"mean verdict-word hits per raw explanation: {df.raw_verdict_hits.mean():.2f}")
print()

# ---- shuffle null: how benign was the swap? ----
M = np.load(R/"results/crop_visual__description_matrix.npz", allow_pickle=True)
S = M["similarity"]
meta = pd.read_csv(R/"data/region_manifest.csv")
perm = json.loads((R/"results/shuffle_seed0.json").read_text(encoding="utf-8"))["mapping"]
print("matrix", S.shape, " perm len", len(perm), " fixed points", sum(i==j for i,j in enumerate(perm)))
tri = np.flatnonzero(meta.split.to_numpy()=="train")
paired = np.array([S[i,i] for i in tri])
shuf   = np.array([S[i,perm[k]] for k,i in enumerate(tri)])
print(f"\nSHUFFLE NULL (train, n={len(tri)})")
print(f"  paired  cosine  mean={paired.mean():.4f}")
print(f"  swapped cosine  mean={shuf.mean():.4f}")
print(f"  swap is ABOVE the row mean:            {(shuf > S[tri].mean(1)).mean()*100:.1f}%")
print(f"  swap beats the original pairing:       {(shuf > paired).mean()*100:.1f}%")
rank = np.array([ (S[i] > S[i,perm[k]]).sum() for k,i in enumerate(tri) ])  # 0 = swapped text is rank-1
print(f"  swapped text still ranks in top-1:     {(rank==0).mean()*100:.1f}%")
print(f"  swapped text still ranks in top-5:     {(rank<5).mean()*100:.1f}%")
print(f"  median rank of the swapped text:       {np.median(rank)+1:.0f} / {S.shape[0]}")
print(f"  median rank of the original text:      {np.median([ (S[i] > S[i,i]).sum() for i in tri ])+1:.0f} / {S.shape[0]}")
