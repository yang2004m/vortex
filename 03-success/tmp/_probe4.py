import pandas as pd, numpy as np, sys, torch
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C
sys.path.insert(0, r"D:\success\AuroraAlign-ECPR\src")
from models.adapters import ClassPrototypeModel
torch.set_num_threads(4)
idx, emb = C.load_candidates()
d = pd.read_csv(r"D:\success\data_inference\predictions.csv")
d["stem"]=["%s"%str(r).replace("\\","/").rsplit("/",1)[-1].rsplit(".",1)[0] for r in d.relative]
d=d.drop_duplicates("stem").set_index("stem")
ml = idx[idx.scale.isin(("medium","large"))]
scores=[]
for f in range(5):
    m=ClassPrototypeModel(dim=2048,hidden=256,dropout=0.1,gamma_init=0.1)
    m.load_state_dict(torch.load(rf"D:\success\AuroraAlign-CDG\checkpoints\baseline\E3\fold{f}_seed0.pt",map_location="cpu",weights_only=False))
    m.eval()
    with torch.no_grad():
        z=torch.tensor(emb); h,p,n=m(z); scores.append((h@p-h@n).numpy().astype(np.float64))
mean=np.mean(scores,axis=0)
for iid in ["c_N20031222G135831","original100_target_T0001","c_N20031225G132630"]:
    g=ml[ml.image_id==iid]
    rows=g["row"].to_numpy()
    rec=d.loc[iid]
    print("=== ",iid, "n_ml",len(rows))
    key={(round(float(b[0]),3),round(float(b[1]),3),round(float(b[2]),3),round(float(b[3]),3)):r for b,r in zip(g[["xmin","ymin","xmax","ymax"]].to_numpy(float),rows)}
    for k in range(1,6):
        b=rec[f"top{k}_box"]; s=float(rec[f"top{k}_score"])
        bb=tuple(round(float(v),3) for v in b.split())
        r=key.get(bb)
        print(f"  k{k} {bb} theirs={s:.6f} mine5f={mean[r]:.6f} f0={scores[0][r]:.4f} f1={scores[1][r]:.4f} f2={scores[2][r]:.4f} f3={scores[3][r]:.4f} f4={scores[4][r]:.4f}")
    # my top5 on 65 windows
    bx=[]; sc=[]
    order=np.argsort(-mean[rows])
    from src.data.candidates import topk_boxes as tk
    bb2,ss2=tk(g[["xmin","ymin","xmax","ymax"]].to_numpy(float), mean[rows],k=5,iou=0.3)
    for b,sv in zip(bb2,ss2): print(f"    mine {tuple(round(float(x),1) for x in b)} {sv:.6f}")
