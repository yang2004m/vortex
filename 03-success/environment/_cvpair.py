import pandas as pd, numpy as np
r=r"D:\success\GeoAurora-VL-v2\results\phase9_reliability\cv_runs.csv"
d=pd.read_csv(r)
cols=["recall@5_iou0.3","recall@5_iou0.5","mean_best_iou@5","pointing@1","image_fpr"]
per=d.groupby(["config","fold"])[cols].mean().reset_index()
base=per[per.config=="E0_base"].set_index("fold")
rows=[]
for c,g in per.groupby("config"):
    if c=="E0_base": continue
    g=g.set_index("fold")
    row={"config":c}
    for col in cols:
        diff=(g[col]-base[col]).dropna()
        row[col+"_delta_mean"]=round(float(diff.mean()),4)
        row[col+"_delta_std"]=round(float(diff.std()),4)
        row[col+"_n_folds_improved"]=int((diff>0).sum())
        row[col+"_n_folds"]=int(len(diff))
    rows.append(row)
out=pd.DataFrame(rows)
print(out.T.to_string())
out.to_csv(r"D:\success\GeoAurora-VL-v2\results\phase9_reliability\cv_paired_vs_base.csv",index=False,encoding="utf-8-sig")
