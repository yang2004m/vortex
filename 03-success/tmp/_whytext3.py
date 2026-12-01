import json, re, collections
import numpy as np
from pathlib import Path
W = Path(r"D:/success"); R = W/"AuroraEvidence-300"
man = json.loads((R/"data/manifest.json").read_text(encoding="utf-8"))

for split in ["train","val","test"]:
    per = [len(x["regions"]) for x in man[split]]
    c = collections.Counter(per)
    print(f"{split:5}: {len(man[split])} images, {sum(per)} regions | regions-per-image {dict(sorted(c.items()))}")

print()
# class-ish signal in the text, per split
pat = {"return/fold (curl)": r"return|fold|curl|spiral",
       "plain/negative words": r"\bnot\b|plain|smooth|ordinary|without|no local",
       "unresolved caveat": r"unresolved"}
for split in ["train","val","test"]:
    regs = [r for x in man[split] for r in x["regions"]]
    n = len(regs)
    print(f"{split:5} n={n:3d}  " + "  ".join(
        f"{k}={sum(bool(re.search(v, r['description'].lower())) for r in regs)}/{n}" for k,v in pat.items()))

# text-text redundancy: how many *distinct semantic clusters*?
M = np.load(R/"results"/"description__description_matrix.npz", allow_pickle=True)["similarity"]
meta = __import__("pandas").read_csv(R/"data/region_manifest.csv")
tr = np.flatnonzero(meta.split.to_numpy()=="train")
sub = M[np.ix_(tr,tr)]
off = sub[~np.eye(len(tr), dtype=bool)]
print(f"\nTRAIN description pairwise cosine: mean={off.mean():.4f}  p5={np.percentile(off,5):.4f}  p95={np.percentile(off,95):.4f}")
print(f"fraction of train text pairs with cosine > 0.8: {(off>0.8).mean()*100:.1f}%")
print(f"fraction of train text pairs with cosine > 0.9: {(off>0.9).mean()*100:.1f}%")

# test retrieval is at chance?
import pandas as pd
rs = pd.read_csv(R/"results/retrieval_summary.csv")
r = rs[(rs.modality=="crop_visual__description") & (rs.split=="test")].iloc[0]
print(f"\ncrop_visual <-> description, TEST: exact R@1={r.exact_r1:.4f} (chance 1/22={1/22:.4f}), "
      f"R@5={r.exact_r5:.4f} (chance 5/22={5/22:.4f}), paired_margin={r.paired_margin:.4f}")
