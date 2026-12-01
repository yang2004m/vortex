import pandas as pd, numpy as np, sys, torch, hashlib
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C
sys.path.insert(0, r"D:\success\AuroraAlign-ECPR\src")
from models.adapters import ClassPrototypeModel
from data.candidates import topk_boxes as tk
torch.set_num_threads(4)
idx, emb = C.load_candidates()
A = C.load_images("A")
d = pd.read_csv(r"D:\success\data_inference\predictions.csv")
d["stem"]=["%s"%str(r).replace("\\","/").rsplit("/",1)[-1].rsplit(".",1)[0] for r in d.relative]
d=d.drop_duplicates("stem").set_index("stem")
ml = idx[idx.scale.isin(("medium","large"))]
scores=[]
for f in range(5):
    m=ClassPrototypeModel(dim=2048,hidden=256,dropout=0.1,gamma_init=0.1)
    m.load_state_dict(torch.load(rf"D:\success\AuroraAlign-CDG\checkpoints\baseline\E3\fold{f}_seed0.pt",map_location="cpu",weights_only=False)); m.eval()
    with torch.no_grad():
        z=torch.tensor(emb); h,p,n=m(z); scores.append((h@p-h@n).numpy().astype(np.float64))
mean=np.mean(scores,axis=0)
rows_of={str(k):g["row"].to_numpy() for k,g in ml.groupby("image_id")}
boxes_of={str(k):g[["xmin","ymin","xmax","ymax"]].to_numpy(float) for k,g in ml.groupby("image_id")}
recs=[]
for iid,rows in rows_of.items():
    rec=d.loc[iid]; key={(round(float(b[0]),3),round(float(b[1]),3),round(float(b[2]),3),round(float(b[3]),3)):r for b,r in zip(boxes_of[iid],rows)}
    theirs=[]; mine=[]
    for k in range(1,6):
        bb=tuple(round(float(v),3) for v in str(rec[f"top{k}_box"]).split()); theirs.append(float(rec[f"top{k}_score"])); mine.append(mean[key[bb]])
    theirs=np.array(theirs); mine=np.array(mine)
    myb,mys=tk(boxes_of[iid],mean[rows],k=5,iou=0.3)
    same1 = tuple(round(float(x),1) for x in myb[0])==tuple(round(float(v),1) for v in str(rec["top1_box"]).split())
    recs.append({"image_id":iid,"max_delta":float(np.abs(theirs-mine).max()),"top1_delta":float(mine[0]-theirs[0]),
                 "spearman":float(pd.Series(theirs).corr(pd.Series(mine),method="spearman")),"top1_same":same1,
                 "their_top1":float(theirs[0]),"my_top1":float(mine[0])})
R=pd.DataFrame(recs)
print(R.max_delta.describe().to_dict())
print("median max_delta",R.max_delta.median(),"top1_same",R.top1_same.sum(),"/",len(R))
print("spearman==1 count",(R.spearman>0.999).sum())
print("worst 8:"); print(R.sort_values("max_delta",ascending=False).head(8).to_string())
print("best 5:"); print(R.sort_values("max_delta").head(5).to_string())
# file hash comparison for worst image vs its Set A path
w=R.sort_values("max_delta",ascending=False).iloc[0].image_id
pA=A[A.image_id==w].iloc[0].path
rel=d.loc[w].relative
pAll=r"D:\success\data\\(rel)"
def sha(p):
    h=hashlib.sha256(); h.update(open(p,"rb").read()); return h.hexdigest()
print("worst", w); print("A path", pA, sha(pA)); print("all path", pAll, sha(pAll) if __import__('os').path.exists(pAll) else "MISSING")
