import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
d=pd.read_csv(r"D:\success\GeoAurora-VL\results\phase3_fusion\scored_candidates_medium.csv")
d["dist_center"]=np.hypot((d.xmin+d.xmax)/2-220,(d.ymin+d.ymax)/2-220)
d["score_center"]=-d.dist_center
def within_auc(df,col):
    out=[]
    for img,g in df.groupby("image_id"):
        p=g[g.is_positive]; n=g[~g.is_positive]
        if p.empty or n.empty: continue
        pv=p[col].values[:,None]; nv=n[col].values[None,:]
        out.append(((pv>nv).sum()+0.5*(pv==nv).sum())/(len(p)*len(n)))
    return float(np.mean(out)), len(out)
print("within-image AUC(-dist_center):", within_auc(d,"score_center"))
print("within-image AUC(geo):", within_auc(d,"geo_score_strict"))
print("within-image AUC(sem):", within_auc(d,"sem_score"))
# recall@5 with centrality ranking
def r5(df,col,thr):
    hits=[]
    for img,g in df.groupby("image_id"):
        if g.is_positive.sum()==0: continue
        top=g.nlargest(5,col)
        hits.append(float(top.is_positive.any() and (top[top.is_positive].iou_gt.max()>=thr)))
    return float(np.mean(hits))
for sp in ["val","test"]:
    s=d[d.split==sp]
    print(sp, "R@5@0.5 center:", round(r5(s,"score_center",0.5),3), "geo:", round(r5(s,"geo_score_strict",0.5),3), "sem:", round(r5(s,"sem_score",0.5),3))
    print(sp, "R@5@0.3 center:", round(r5(s,"score_center",0.3),3), "geo:", round(r5(s,"geo_score_strict",0.3),3), "sem:", round(r5(s,"sem_score",0.3),3))
# within-image correlation geo vs -dist
cs=[]
for img,g in d.groupby("image_id"):
    if g.is_positive.sum()==0: continue
    cs.append(g[["geo_score_strict","score_center"]].corr(method="spearman").iloc[0,1])
print("mean within-image spearman(geo, -dist):", round(float(np.nanmean(cs)),3))
