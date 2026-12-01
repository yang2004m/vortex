import pandas as pd, numpy as np, sys, torch, hashlib, os
from PIL import Image
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C
sys.path.insert(0, r"D:\success\AuroraAlign-ECPR\src")
torch.set_num_threads(4)
idx, emb = C.load_candidates()
A = C.load_images("A").set_index("image_id")
d = pd.read_csv(r"D:\success\data_inference\predictions.csv")
d["stem"] = [str(r).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0] for r in d.relative]
d = d.drop_duplicates("stem").set_index("stem")
ml = idx[idx.scale.isin(("medium", "large"))]
rows_of = {str(k): g["row"].to_numpy() for k, g in ml.groupby("image_id")}
boxes_of = {str(k): g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float) for k, g in ml.groupby("image_id")}

from models.adapters import ClassPrototypeModel
m = ClassPrototypeModel(dim=2048, hidden=256, dropout=0.1, gamma_init=0.1)
m.load_state_dict(torch.load(r"D:\success\AuroraAlign-CDG\checkpoints\baseline\E3\fold0_seed0.pt",
                            map_location="cpu", weights_only=False))
m.eval()
with torch.no_grad():
    z = torch.tensor(emb); h, p, nn = m(z); s0 = (h @ p - h @ nn).numpy().astype(np.float64)

recs = []
for iid, rows in rows_of.items():
    rec = d.loc[iid]
    key = {(round(float(b[0]), 3), round(float(b[1]), 3), round(float(b[2]), 3),
            round(float(b[3]), 3)): r for b, r in zip(boxes_of[iid], rows)}
    theirs, mine = [], []
    for k in range(1, 6):
        bb = tuple(round(float(v), 3) for v in str(rec[f"top{k}_box"]).split())
        theirs.append(float(rec[f"top{k}_score"])); mine.append(s0[key[bb]])
    recs.append({"image_id": iid, "their_top1": theirs[0], "my_top1_f0": mine[0],
                 "d_top1": mine[0] - theirs[0],
                 "d_max": float(np.abs(np.array(mine) - np.array(theirs)).max())})
R = pd.DataFrame(recs)
info = idx.groupby("image_id").agg(set=("set", "first"), label=("label", "first")).reset_index()
R = R.merge(info, on="image_id")
print(R.groupby(["set", "label"]).d_max.describe().to_string())
R2 = R.merge(A.reset_index()[["image_id", "batch", "outer_fold"]], on="image_id", how="left")
print("\nby batch:")
print(R2.groupby("batch").d_max.agg(["count", "median", "max"]).to_string())
print("\nsmall-delta (<0.05) by batch:")
print(R2[R2.d_max < 0.05].batch.value_counts().to_string())
print("\nlarge-delta (>1) by batch:")
print(R2[R2.d_max > 1].batch.value_counts().to_string())

worst = R2.sort_values("d_max", ascending=False).head(6)
for _, r in worst.iterrows():
    rel = d.loc[r.image_id].relative
    pA = A.loc[r.image_id, "path"]
    pall = os.path.join(r"D:\success\data", rel.replace("/", os.sep))
    def sha(p):
        try:
            return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
        except Exception as e:
            return "MISSING"
    def wh(p):
        try:
            im = Image.open(p); return f"{im.width}x{im.height}"
        except Exception:
            return "?"
    print(r.image_id, "| A:", sha(pA), wh(pA), "| all_data:", sha(pall), wh(pall),
          "| rel:", rel.encode("ascii", "replace").decode())
