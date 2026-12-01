import pandas as pd, numpy as np
idx = pd.read_csv(r"D:\success\predict_boxes_all_schemes\data\setB_windows_index.csv")
print("setB index:", idx.shape, list(idx.columns))
print(idx.groupby("image_id").agg(n=("patch_id","size"), w=("image_width","first"), h=("image_height","first")).to_string())
pr = pd.read_csv(r"D:\success\predict_boxes_all_schemes\preds\AuroraAlign-MSP_B.csv")
d = idx.groupby("image_id")[["image_width","image_height"]].first()
bad = []
for iid, g in pr.groupby("image_id"):
    w, h = d.loc[iid]
    if (g.x1 > w + 1e-6).any() or (g.y1 > h + 1e-6).any() or (g.x0 < -1e-6).any() or (g.y0 < -1e-6).any():
        bad.append(iid)
print("B boxes outside image bounds:", bad)
# does the top-1 for each B image match the window with the max averaged score?
print("n windows per image in predictions grid ok:", (pr.groupby('image_id').size()==5).all())
