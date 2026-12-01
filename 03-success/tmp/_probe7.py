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
print("EvalCache: n cand", len(c["emb"]), "n imgs", len(c["images"]), "sorted?", c["images"][:3])
print("subset idx order sample:", c["idx"][["image_id","xmin"]].head(3).to_dict("records"))

idx, emb = C.load_candidates()
win = C.ImageWindows(idx)
imgs = C.load_images("A")
ids = sorted(imgs.loc[imgs.outer_fold==0, "image_id"].astype(str))
B = np.vstack([win.boxes(i) for i in ids]); E = np.vstack([emb[win.rows(i)] for i in ids])
print("mine: n cand", len(B), "n imgs", len(ids))
# compare box sets
a = np.sort(c["boxes"], axis=0)
b = np.sort(B, axis=0)
print("box multiset equal:", a.shape == b.shape and np.allclose(a, b, atol=1e-9))
print("emb shape", c["emb"].shape, E.shape)
# match rows by box coordinates to compare embedding vectors
dfa = pd.DataFrame(c["boxes"], columns=["xmin","ymin","xmax","ymax"]); dfa["ia"] = np.arange(len(dfa))
dfb = pd.DataFrame(B, columns=["xmin","ymin","xmax","ymax"]); dfb["ib"] = np.arange(len(dfb))
m = dfa.merge(dfb, on=["xmin","ymin","xmax","ymax"], how="inner")
print("matched", len(m))
ea = c["emb"][m.ia.to_numpy()]; eb2 = E[m.ib.to_numpy()]
print("emb max abs diff", np.abs(ea.astype(np.float64)-eb2.astype(np.float64)).max())
w = prototype_direction(data.region_z, data.y, mask=(data.fold != 0))
refs_a = local_reference(c["emb"], c["boxes"], cfg)["refs"]
refs_b = local_reference(E, B, cfg)["refs"]
ra = refs_a[m.ia.to_numpy()]; rb = refs_b[m.ib.to_numpy()]
print("refs max abs diff", np.abs(ra-rb).max())
sa = ((c["emb"][m.ia.to_numpy()].astype(np.float64) - ra) @ w)
sb = ((eb2.astype(np.float64) - rb) @ w)
print("score max abs diff", np.abs(sa-sb).max())
