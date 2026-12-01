import pandas as pd, numpy as np
d=pd.read_csv(r"D:\success\GeoAurora-VL\results\phase3_fusion\scored_candidates_medium.csv")
d["cx"]=(d.xmin+d.xmax)/2; d["cy"]=(d.ymin+d.ymax)/2
d["dist_center"]=np.hypot(d.cx-220, d.cy-220)
print("pos mean dist_center", round(d[d.is_positive].dist_center.mean(),2), " all", round(d.dist_center.mean(),2))
print("spearman geo vs dist_center:", round(d[["geo_score_strict","dist_center"]].corr(method="spearman").iloc[0,1],3))
print("spearman sem vs dist_center:", round(d[["sem_score","dist_center"]].corr(method="spearman").iloc[0,1],3))
# AUC of -dist_center as a ranker (closer = positive)
from sklearn.metrics import roc_auc_score
print("AUC(-dist_center):", round(roc_auc_score(d.is_positive.astype(int), -d.dist_center),3))
print("AUC(img_std):", round(roc_auc_score(d.is_positive.astype(int), d.img_std.fillna(0)),3))
print("AUC(geo):", round(roc_auc_score(d.is_positive.astype(int), d.geo_score_strict),3))
# per-image rank of positive by dist_center
wins=[];n=0
for img,g in d.groupby("image_id"):
    p=g[g.is_positive]
    if p.empty: continue
    neg=g[~g.is_positive]
    wins.append(((p.dist_center.values[:,None] < neg.dist_center.values[None,:]).sum()+0.5*(p.dist_center.values[:,None]==neg.dist_center.values[None,:]).sum())/(len(p)*len(neg)))
    n+=1
print("within-image AUC(-dist_center):", round(float(np.mean(wins)),3), "images", n)
