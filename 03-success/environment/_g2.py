import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
pd.set_option("display.width",240)
d=pd.read_csv(r"D:\success\GeoAurora-VL\results\phase1_geometry\geometry_features_regions.csv")
num=[c for c in d.columns if d[c].dtype!=object and c not in ("xmin","ymin","xmax","ymax")]
def auc(a,b,col,pos):
    x=pd.concat([d[d.set==a][col], d[d.set==b][col]]).astype(float)
    y=np.r_[np.ones(len(d[d.set==a])), np.zeros(len(d[d.set==b]))]
    m=np.isfinite(x); 
    if m.sum()<10 or len(np.unique(y[m]))<2: return np.nan
    v=roc_auc_score(y[m],x[m]); return v if pos else 1-v
rows=[]
for c in num:
    rows.append({"feat":c,"auc_gt_vs_neg":auc("gt_crop","neg_random",c,True),"auc_gt_vs_rand":auc("gt_crop","within_random",c,True)})
r=pd.DataFrame(rows).dropna()
r["abs_neg"]=(r.auc_gt_vs_neg-0.5).abs(); r["abs_rand"]=(r.auc_gt_vs_rand-0.5).abs()
print("top by |gt vs neg_random|:"); print(r.sort_values("abs_neg",ascending=False).head(12).round(3).to_string(index=False))
print("\ntop by |gt vs within_random|:"); print(r.sort_values("abs_rand",ascending=False).head(12).round(3).to_string(index=False))
print("\nreliability factors by set:")
print(d.groupby("set")[[c for c in d.columns if c.startswith("reliab_")]].mean().round(3).T.to_string())
