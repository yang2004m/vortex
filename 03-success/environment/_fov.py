import pandas as pd, numpy as np
d=pd.read_csv(r"D:\success\aurora_qwen_embedding_study\results\E3_patch_localization\patch_scores_medium.csv")
col="D_proto_T1_balanced"
d=d.dropna(subset=["fov_frac",col])
print("n",len(d))
bins=[0,0.25,0.5,0.75,0.9,1.01]
d["bin"]=pd.cut(d["fov_frac"],bins)
print(d.groupby("bin")[col].agg(["count","mean","median","std"]).round(4).to_string())
print("corr fov_frac vs score:", round(float(np.corrcoef(d["fov_frac"],d[col])[0,1]),4))
# per-image: is the top-1 patch in a dark corner?
d2=pd.read_csv(r"D:\success\aurora_qwen_embedding_study\results\E3_patch_localization\patch_scores_small.csv")
d2=d2.dropna(subset=["fov_frac"])
g=d2.loc[d2.groupby("image_id")["D_proto_T1_balanced"].idxmax()]
print("small top-1 fov_frac mean:", round(g["fov_frac"].mean(),3), " frac<0.3:", round((g["fov_frac"]<0.3).mean(),3))
print("all small patches fov_frac mean:", round(d2["fov_frac"].mean(),3))
