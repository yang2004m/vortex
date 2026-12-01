import sys, numpy as np, pandas as pd
sys.path.insert(0, r"D:\success\AuroraAlign-CDG\src")
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
from cdg_utils.common import load_config
from data.bundle import load_bundle
from evaluation.localize import EvalCache
from reference.local_reference import local_reference
from text.semantic_contrast import prototype_direction
import common_io as C

cfg = load_config("differential"); ev = load_config("evaluation")
data = load_bundle(with_candidates=True)
cache = EvalCache(data, ev)
c = cache.get(0, "test")
idx, emb = C.load_candidates()
win = C.ImageWindows(idx)
imgs = C.load_images("A")
ids = sorted(imgs.loc[imgs.outer_fold==0, "image_id"].astype(str))
B = np.vstack([win.boxes(i) for i in ids]); E = np.vstack([emb[win.rows(i)] for i in ids])

# map: for each candidate in EvalCache order find its position in mine (image_id + box)
ca = c["idx"][["image_id","xmin","ymin","xmax","ymax"]].copy(); ca["ia"] = np.arange(len(ca))
cb = pd.DataFrame({"image_id": np.repeat(ids, [len(win.rows(i)) for i in ids])})
cb[["xmin","ymin","xmax","ymax"]] = B; cb["ib"] = np.arange(len(cb))
m = ca.merge(cb, on=["image_id","xmin","ymin","xmax","ymax"], how="inner")
print("matched", len(m), "of", len(ca), "/", len(cb))
ia = m.ia.to_numpy(); ib = m.ib.to_numpy()
print("emb max abs diff", float(np.abs(c["emb"][ia].astype(np.float64) - E[ib].astype(np.float64)).max()))
w = prototype_direction(data.region_z, data.y, mask=(data.fold != 0))
ra = local_reference(c["emb"], c["boxes"], cfg)["refs"]
rb = local_reference(E, B, cfg)["refs"]
sub = np.random.default_rng(0).choice(len(ia), 400, replace=False)
d = np.abs(ra[ia[sub]] - rb[ib[sub]]).max(axis=1)
print("refs diff on 400 sample: max", float(d.max()), "n>1e-5:", int((d>1e-5).sum()))
sa = (c["emb"][ia].astype(np.float64) - ra[ia]) @ w
sb = (E[ib].astype(np.float64) - rb[ib]) @ w
print("score diff matched: max", float(np.abs(sa-sb).max()), "mean", float(np.abs(sa-sb).mean()))
print("score range:", float(sa.min()), float(sa.max()))
# how many refs differ at all
k = 200
print("first differing candidate:", int(np.argmax(np.abs(ra[ia[:k]]-rb[ib[:k]]).max(axis=1))))
