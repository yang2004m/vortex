import pandas as pd, numpy as np
pd.set_option("display.width",260)
d=pd.read_csv(r"D:\success\GeoAurora-VL\results\phase3_fusion\scored_candidates_medium.csv")
g=pd.read_csv(r"D:\success\GeoAurora-VL\results\phase1_geometry\geometry_features_medium.csv")
img="original100_target_T0001"
pos=[165,165,275,275]
sub=g[g.image_id==img].copy()
is_pos=((sub.xmin==165)&(sub.ymin==165))
cols=[c for c in g.columns if g[c].dtype!=object and c not in ("xmin","ymin","xmax","ymax","q_g","geom_ok") and not c.startswith(("img_","winding_center","reliab_"))]
diff=[]
for c in cols:
    a=sub.loc[is_pos,c].astype(float).mean(); b=sub.loc[~is_pos,c].astype(float).median()
    sd=sub[c].astype(float).std()+1e-9
    diff.append((c,a,b,(a-b)/sd))
r=pd.DataFrame(diff,columns=["feat","pos","others_med","z_diff"]).sort_values("z_diff",key=lambda s:-s.abs())
print(r.head(15).round(3).to_string(index=False))
