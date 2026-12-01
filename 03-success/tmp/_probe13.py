import pandas as pd, numpy as np
W=r"D:\success\predict_boxes_all_schemes"
idx=pd.read_csv(W+r"\data\setB_windows_index.csv")
wh=idx.groupby("image_id")[["image_width","image_height"]].first()
for s in ["GeoAurora-VL","GeoAurora-VL-v2"]:
    for sp in ["A","B"]:
        d=pd.read_csv(W+fr"\preds\{s}_{sp}.csv")
        ok_rows = d.groupby("image_id").size().eq(5).all()
        print(f"{s}_{sp}: rows={len(d)} images={d.image_id.nunique()} 5rows/img={ok_rows} splits={d.split.unique()} folds={sorted(d.fold.unique())}")
    b=pd.read_csv(W+fr"\preds\{s}_B.csv")
    m=b.merge(wh, left_on="image_id", right_index=True, how="left")
    inside = ((m.x0>=0)&(m.y0>=0)&(m.x1<=m.image_width+0.5)&(m.y1<=m.image_height+0.5)).mean()
    print(f"   B boxes inside image: {inside:.3f}")
d=pd.read_csv(W+r"\preds\GeoAurora-VL_B.csv"); print(d.head(6).to_string())
