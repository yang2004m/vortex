import pandas as pd, numpy as np, sys, torch, hashlib, os
from PIL import Image
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C
sys.path.insert(0, r"D:\success\AuroraAlign-ECPR\src")
from models.adapters import ClassPrototypeModel
from data.candidates import topk_boxes as tk
torch.set_num_threads(4)
idx, emb = C.load_candidates()
A = C.load_images("A").set_index("image_id")
d = pd.read_csv(r"D:\success\data_inference\predictions.csv")
d["stem"] = [str(r).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0] for r in d.relative]
print("dup stems:", int(d.stem.duplicated().sum()))
d = d.drop_duplicates("stem").set_index("stem")
ml = idx[idx.scale.isin(("medium", "large"))]
rows_of = {str(k): g["row"].to_numpy() for k, g in ml.groupby("image_id")}
boxes_of = {str(k): g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float) for k, g in ml.groupby("image_id")}
m = ClassPrototypeModel(dim=2048, hidden=256, dropout=0.1, gamma_init=0.1)
m.load_state_dict(torch.load(r"D:\success\AuroraAlign-CDG\checkpoints\baseline\E3\fold0_seed0.pt",
                            map_location="cpu", weights_only=False)); m.eval()
with torch.no_grad():
    z = torch.tensor(emb); h, p, nn = m(z); s0 = (h @ p - h @ nn).numpy().astype(np.float64)

def sha(p):
    try:
        return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    except Exception:
        return "MISSING"
def wh(p):
    try:
        im = Image.open(p); return f"{im.width}x{im.height}"
    except Exception:
        return "?"

neg = [i for i in rows_of if i not in set(A.index[A.label == 0].tolist()) or True]
# negatives = set 'negative'
negs = [str(x) for x in idx[idx.set == "negative"].image_id.unique()]
rows_chk = []
for iid in negs:
    if iid not in d.index:
        continue
    rec = d.loc[iid]
    key = {(round(float(b[0]), 3), round(float(b[1]), 3), round(float(b[2]), 3),
            round(float(b[3]), 3)): r for b, r in zip(boxes_of[iid], rows_of[iid])}
    ds = []
    for k in range(1, 6):
        bb = tuple(round(float(v), 3) for v in str(rec[f"top{k}_box"]).split())
        ds.append(abs(s0[key[bb]] - float(rec[f"top{k}_score"])))
    myb, mys = tk(boxes_of[iid], s0[rows_of[iid]], k=5, iou=0.3)
    rows_chk.append({"image_id": iid, "d_max": max(ds),
                     "their_top1": float(rec.top1_score), "my_top1": float(mys[0]),
                     "their_top1_box": str(rec.top1_box), "my_top1_box": " ".join(f"{v:.1f}" for v in myb[0])})
Rn = pd.DataFrame(rows_chk).sort_values("d_max", ascending=False)
print(Rn.head(6).to_string())
print(Rn.d_max.describe().to_dict())
for _, r in Rn.head(4).iterrows():
    rel = d.loc[r.image_id].relative
    pA = A.loc[r.image_id, "path"]
    pall = os.path.join(r"D:\success\data", rel.replace("/", os.sep))
    print(r.image_id, "| A:", sha(pA), wh(pA), pA.encode("ascii", "replace").decode())
    print("   all_data:", sha(pall), wh(pall), pall.encode("ascii", "replace").decode())
    print("   their top1", r.their_top1_box, r.their_top1, "| my top1", r.my_top1_box, r.my_top1)
