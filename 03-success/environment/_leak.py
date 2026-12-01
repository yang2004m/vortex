import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
d=pd.read_csv(r"D:\success\GeoAurora-VL\results\phase3_fusion\scored_candidates_medium.csv")
g=pd.read_csv(r"D:\success\GeoAurora-VL\results\phase1_geometry\geometry_features_medium.csv")
g["patch_id"]=g["item_id"]
cols=[c for c in g.columns if g[c].dtype!=object and c not in ("xmin","ymin","xmax","ymax","q_g","geom_ok") and not c.startswith(("img_","winding_center","reliab_","fov_frac"))]
d=d.merge(g[["patch_id"]+cols],on="patch_id",how="left",suffixes=("","_g"))
print("merged", d.shape, "nan frac", round(float(d[cols].isna().mean().mean()),3))
tr=d[(d.split=="train")&(d.y_strict>=0)]
def fit(cols_use, train, seed=0):
    m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5,class_weight="balanced"))
    med=train[cols_use].median()
    m.fit(train[cols_use].fillna(med).replace([np.inf,-np.inf],0), train["y_strict"].astype(int))
    return m, med
m,med=fit(cols,tr)
d["s"]=m.decision_function(d[cols].fillna(med).replace([np.inf,-np.inf],0))
def wiauc(df,col):
    out=[]
    for img,gg in df.groupby("image_id"):
        p=gg[gg.is_positive]; n=gg[~gg.is_positive]
        if p.empty or n.empty: continue
        pv=p[col].values[:,None]; nv=n[col].values[None,:]
        out.append(((pv>nv).sum()+0.5*(pv==nv).sum())/(len(p)*len(n)))
    return np.mean(out), len(out)
print("REAL within-image AUC:", wiauc(d,"s"))
# top-1 IoU
tops=[]
for img,gg in d[d.split=="test"].groupby("image_id"):
    if gg.is_positive.sum()==0: continue
    tops.append(gg.loc[gg["s"].idxmax(),"iou_gt"])
print("test top-1 IoU: median", round(float(np.median(tops)),3), "mean", round(float(np.mean(tops)),3))
# null: shuffle features within image
rng=np.random.default_rng(0)
dn=d.copy()
for img,idx in dn.groupby("image_id").groups.items():
    perm=rng.permutation(len(idx))
    dn.loc[idx,cols]=d.loc[idx,cols].to_numpy()[perm]
trn=dn[(dn.split=="train")&(dn.y_strict>=0)]
m2,med2=fit(cols,trn)
dn["s"]=m2.decision_function(dn[cols].fillna(med2).replace([np.inf,-np.inf],0))
print("SHUFFLED within-image AUC:", wiauc(dn,"s"))
