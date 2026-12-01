import pandas as pd, numpy as np
d = pd.read_csv(r"D:\success\predict_boxes_all_schemes\preds\AuroraAlign-ECPR_B.csv")
b1 = d[d.image_id=="B01_data1_001"].sort_values("rank").reset_index(drop=True)
b3 = d[d.image_id=="B03_tscam_train1"].sort_values("rank").reset_index(drop=True)
cols=["rank","x0","y0","x1","y1","score"]
print("B01==B03 boxes+scores:", b1[cols].equals(b3[cols]))
print(b1[cols].to_string()); print(b3[cols].to_string())
a = pd.read_csv(r"D:\success\predict_boxes_all_schemes\preds\AuroraAlign-ECPR_A.csv")
print("\nA per-fold rows:", a.groupby("fold").size().to_dict())
print("A images per fold:", a.groupby("fold").image_id.nunique().to_dict())
