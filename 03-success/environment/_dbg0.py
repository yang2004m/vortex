import pandas as pd, numpy as np
from pathlib import Path
ann=pd.read_csv(r"D:\success\aurora_qwen_embedding_study\data\annotations\annotated_images.csv")
neg=pd.read_csv(r"D:\success\aurora_qwen_embedding_study\data\annotations\negative_images.csv")
rows=[]
for _,r in ann.iterrows():
    g=r["date_group"]; g=str(g) if isinstance(g,str) and g else "undated_seq"
    rows.append({"image_id":r["image_id"],"label":1,"date_group":g})
for _,r in neg.iterrows():
    g=str(r["date_group"]) if isinstance(r["date_group"],str) and r["date_group"] else "neg_undated"
    rows.append({"image_id":r["image_id"],"label":0,"date_group":g})
df=pd.DataFrame(rows)
gstat=df.groupby("date_group").apply(lambda g: pd.Series({"n_pos":int((g["label"]==1).sum()),"n_neg":int((g["label"]==0).sum())}), include_groups=False)
print(gstat.head()); print(gstat.dtypes); print(len(gstat), gstat.sum().to_dict())
