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
neg_ids = [str(x) for x in idx[idx.set == "negative"].image_id.unique()]
pos_ids = [str(x) for x in idx[idx.set == "positive"].image_id.unique()]
print("set sizes neg", len(neg_ids), "pos", len(pos_ids))

d = pd.read_csv(r"D:\success\data_inference\predictions.csv")
d["stem"] = [str(r).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0] for r in d.relative]
d = d.drop_duplicates("stem").set_index("stem")

m = ClassPrototypeModel(dim=2048, hidden=256, dropout=0.1, gamma_init=0.1)
m.load_state_dict(torch.load(r"D:\success\AuroraAlign-CDG\checkpoints\baseline\E3\fold0_seed0.pt",
                            map_location="cpu", weights_only=False)); m.eval()
with torch.no_grad():
    z = torch.tensor(emb); h, p, nn = m(z); s0 = (h @ p - h @ nn).numpy().astype(np.float64)

mine = {}
for iid in neg_ids:
    myb, mys = tk(boxes_of[iid], s0[rows_of[iid]], k=5, iou=0.3)
    mine[iid] = {"top1": float(mys[0]), "box": tuple(round(float(v), 1) for v in myb[0])}
T = {}
for iid in neg_ids:
    if iid in d.index:
        T[iid] = {"top1": float(d.loc[iid].top1_score),
                  "box": tuple(round(float(v), 1) for v in str(d.loc[iid].top1_box).split())}

# bijection test: for each negative, is my top1 score found as some other image's fresh top1?
tv = np.array([T[i]["top1"] for i in T])
hits = 0
same_box = 0
pairs = []
for iid, rec in mine.items():
    dd = np.abs(tv - rec["top1"])
    j = int(np.argmin(dd))
    jid = list(T)[j]
    if dd[j] < 5e-3:
        hits += 1
        pairs.append((iid, jid, float(dd[j]), rec["box"], T[jid]["box"]))
        if rec["box"] == T[jid]["box"]:
            same_box += 1
print("neg images:", len(mine), "with fresh top1 value match:", hits, "same box too:", same_box)
print("sample pairs:", pairs[:5])

# how many negatives have fresh top1 within 0.05 of my score at *their* box
close = 0
for iid in T:
    close += int(abs(mine[iid]["top1"] - T[iid]["top1"]) < 0.05)
print("neg top1 agreement <0.05:", close, "/", len(T))
