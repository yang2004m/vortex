import pandas as pd
W=r"D:\success\predict_boxes_all_schemes"
b=pd.read_csv(W+r"\preds\GeoAurora-VL-v2_B.csv")
print(b.shape, b.image_id.nunique()); print(b.groupby("image_id").size().to_dict())
print(b.head(6).to_string())
print("fold values:", b.fold.unique(), "split:", b.split.unique(), "seed:", b.seed.unique())
print("boxes within bounds:", bool(((b.x0>=0)&(b.y0>=0)&(b.x1<=1024)&(b.y1<=1024)).all()))
for o in ["AuroraAlign_B.csv","GeoAurora-VL-v2_B.csv"]:
    d=pd.read_csv(W+r"\preds\\"+o); print(o, d.shape, d.image_id.nunique())
