import pandas as pd, numpy as np, sys, torch
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C
sys.path.insert(0, r"D:\success\AuroraAlign-ECPR\src")
from models.adapters import ClassPrototypeModel
from data.candidates import topk_boxes as tk
torch.set_num_threads(4)
idx, emb = C.load_candidates()
ml = idx[idx.scale.isin(("medium", "large"))]
rows_of = {str(k): g["row"].to_numpy() for k, g in ml.groupby("image_id")}
boxes_of = {str(k): g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float) for k, g in ml.groupby("image_id")}
d = pd.read_csv(r"D:\success\data_inference\predictions.csv")
d["stem"] = [str(r).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0] for r in d.relative]
d = d.drop_duplicates("stem").set_index("stem")
sc = []
for f in range(5):
    m = ClassPrototypeModel(dim=2048, hidden=256, dropout=0.1, gamma_init=0.1)
    m.load_state_dict(torch.load(rf"D:\success\AuroraAlign-CDG\checkpoints\baseline\E3\fold{f}_seed0.pt",
                                map_location="cpu", weights_only=False)); m.eval()
    with torch.no_grad():
        z = torch.tensor(emb); h, p, nn = m(z); sc.append((h @ p - h @ nn).numpy().astype(np.float64))
mean = np.mean(sc, axis=0)

rows = []
for iid, rr in rows_of.items():
    rec = d.loc[iid]
    key = {(round(float(b[0]), 3), round(float(b[1]), 3), round(float(b[2]), 3),
            round(float(b[3]), 3)): r for b, r in zip(boxes_of[iid], rr)}
    theirs, mine = [], []
    for k in range(1, 6):
        bb = tuple(round(float(v), 3) for v in str(rec[f"top{k}_box"]).split())
        theirs.append(float(rec[f"top{k}_score"])); mine.append(mean[key[bb]])
    myb, mys = tk(boxes_of[iid], mean[rr], k=5, iou=0.3)
    top1_same = tuple(round(float(v), 1) for v in myb[0]) == tuple(round(float(v), 1) for v in str(rec.top1_box).split())
    rows.append({"image_id": iid, "boxed": "/boxed/" in str(rec.relative).replace("\\", "/"),
                 "their": theirs, "mine": mine, "d_max": float(np.abs(np.array(mine) - np.array(theirs)).max()),
                 "top1_same": top1_same, "n_windows": int(rec.n_windows)})
R = pd.DataFrame(rows)
for g, lbl in [(R[~R.boxed], "clean-copy (204 neg)"), (R[R.boxed], "boxed-copy (150 GT)")]:
    print(f"{lbl}: n={len(g)} top1_same={int(g.top1_same.sum())} "
          f"d_max_median={g.d_max.median():.4f} d_max_max={g.d_max.max():.4f} "
          f"n_dmax<1e-3={(g.d_max<1e-3).sum()} n_dmax<0.05={(g.d_max<0.05).sum()} n_dmax>1={(g.d_max>1).sum()}")

pairs = []
for _, r in R.iterrows():
    for t, m_ in zip(r.their, r.mine):
        pairs.append({"their": t, "mine": m_, "d": abs(m_ - t)})
P = pd.DataFrame(pairs)
print("\n|delta| by |their score| bucket:")
bins = [0, 0.5, 1.0, 1.5, 1.9, 1.999, 2.01]
P["b"] = pd.cut(P.their.abs(), bins)
print(P.groupby("b", observed=True).d.agg(["count", "median", "mean", "max"]).to_string())
print("\nshare of pairs with |d|<1e-3:", (P.d < 1e-3).mean(), " <0.05:", (P.d < 0.05).mean())
print("share of pairs where |their|>1.9 and |d|<0.05:",
      ((P.their.abs() > 1.9) & (P.d < 0.05)).mean())
print("share of pairs where |their|<1.0 and |d|<0.05:",
      ((P.their.abs() < 1.0) & (P.d < 0.05)).mean())
