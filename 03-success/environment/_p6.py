import pandas as pd
R=r"D:\success\AuroraAlign\results\phase6"
d=pd.read_csv(R+r"\runs.csv").drop_duplicates(["config","fold","seed"], keep="last")
d["ratio"]=d["config"].str.extract(r"_r(\d+)").astype(float)/100
d.loc[d.config=="DE_frozen","ratio"]=0.0
d["method"]=d["config"].str.replace(r"_r\d+","",regex=True)
cols=["test_recall@5_iou0.3","test_recall@5_iou0.5","test_mean_best_iou@5","test_fpr"]
cur=d.groupby(["method","ratio"])[cols].agg(["mean","std","size"]).reset_index()
cur.columns=["method","ratio"]+[f"{a}_{b}" for a,b in cur.columns[2:]]
cur.to_csv(R+r"\data_efficiency_curve.csv",index=False,encoding="utf-8-sig")
print(cur.round(3).to_string(index=False))
