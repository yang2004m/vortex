import sys, numpy as np, pandas as pd
sys.path.insert(0, r"D:\success\AuroraAlign-CDG\src")
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
from cdg_utils.common import load_config
from reference.local_reference import local_reference
import common_io as C

cfg = load_config("differential")
a = pd.read_csv(r"D:\success\predict_boxes_all_schemes\preds\AuroraAlign-CDG_A.csv")
b = pd.read_csv(r"D:\success\predict_boxes_all_schemes\preds\AuroraAlign-CDG_B.csv")
for name, d in (("A", a), ("B", b)):
    print(name, "rows", len(d), "images", d.image_id.nunique(), "split", d.split.unique().tolist(),
          "scheme", d.scheme.unique().tolist(), "seed", d.seed.unique().tolist(),
          "fold", sorted(d.fold.unique().tolist()))
    print("  rank set", sorted(d["rank"].unique().tolist()), "rows/img", d.groupby("image_id").size().unique().tolist())
    print("  score monotone within image:", bool((d.sort_values(["image_id","rank"]).groupby("image_id")["score"].apply(lambda s: np.all(np.diff(s) <= 1e-12))).all()))
    print("  image_score == rank1 score:", bool((d[d["rank"]==1].set_index("image_id")["score"] - d.set_index("image_id")["image_score"].drop_duplicates()).abs().max() < 1e-12))
    print("  box validity x1>x0, y1>y0:", bool(((d.x1>d.x0)&(d.y1>d.y0)).all()), "max coord", float(max(d.x1.max(), d.y1.max())), "min", float(min(d.x0.min(), d.y0.min())))
    print("  finite scores:", bool(np.isfinite(d.score).all() and np.isfinite(d.image_score).all()))

# Set B cross-image reference fraction
s = pd.read_csv(r"D:\success\predict_boxes_all_schemes\data\setB_windows_index.csv")
e = C.l2(np.load(r"D:\success\predict_boxes_all_schemes\data\setB_emb.npy").astype(np.float32))
ids = sorted(s.image_id.unique().tolist())
mask = s.image_id.isin(ids).to_numpy()
pos = np.flatnonzero(mask); img_of = s.image_id.to_numpy()[pos]
boxes = s.loc[mask, ["xmin","ymin","xmax","ymax"]].to_numpy(float)
lr = local_reference(e[pos], boxes, cfg)
n_ref = sum(len(x) for x in lr["idxs"]); n_cross = sum(int((img_of[x] != img_of[i]).sum()) for i, x in enumerate(lr["idxs"]))
print("SetB refs:", n_ref, "cross-image:", n_cross, f"({n_cross/max(n_ref,1):.3f})")
# Set A cross-image fraction (fold0) quick recompute
idx, emb = C.load_candidates()
imgs = C.load_images("A")
ids0 = sorted(imgs.loc[imgs.outer_fold==0, "image_id"].astype(str))
keep = idx.image_id.astype(str).isin(set(ids0)).to_numpy(); p0 = np.flatnonzero(keep)
img0 = idx.image_id.astype(str).to_numpy()[p0]; bx0 = idx.loc[keep, ["xmin","ymin","xmax","ymax"]].to_numpy(float)
lr0 = local_reference(emb[p0], bx0, cfg)
nr = sum(len(x) for x in lr0["idxs"]); nc = sum(int((img0[x] != img0[i]).sum()) for i, x in enumerate(lr0["idxs"]))
print("SetA fold0 refs:", nr, "cross-image:", nc, f"({nc/max(nr,1):.3f})")
