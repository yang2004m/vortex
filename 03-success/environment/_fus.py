import pandas as pd, numpy as np
pd.set_option("display.width",240)
d=pd.read_csv(r"D:\success\GeoAurora-VL\results\phase3_fusion\scored_candidates_medium.csv")
print("rows",len(d), "pos",int(d.is_positive.sum()))
g=d[d.is_positive]
print(g[["image_id","xmin","ymin","xmax","ymax","iou_gt","geo_score_strict","sem_score"]].head(8).to_string(index=False))
img=g.image_id.iloc[0]
sub=d[d.image_id==img]
print("\nimage",img,"n",len(sub),"pos in img",int(sub.is_positive.sum()))
print("geo score describe:", sub.geo_score_strict.describe().round(4).to_dict())
print("rank of positives:", sub.sort_values("geo_score_strict",ascending=False).reset_index().index[sub.sort_values("geo_score_strict",ascending=False).is_positive.values].tolist())
print("\ncorr geo_score vs iou_gt:", round(float(np.corrcoef(d.geo_score_strict, d.iou_gt)[0,1]),3))
print("nan frac in geometry cols:", d.filter(like="kappa_").isna().mean().mean().round(3))
