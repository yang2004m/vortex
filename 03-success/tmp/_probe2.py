import pandas as pd, numpy as np, sys
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C
d = pd.read_csv(r"D:\success\data_inference\predictions.csv")
print(d.shape, d.columns.tolist())
print(d.tail(3)[["relative","width","height","n_windows","top1_score"]].to_string())
print("unique relative", d.relative.nunique())
# derive stem
d["stem"] = [str(r).replace("\\","/").rsplit("/",1)[-1].rsplit(".",1)[0] for r in d.relative]
A = C.load_images("A")
ov = sorted(set(d.stem) & set(A.image_id))
print("overlap with Set A ids:", len(ov))
print(ov[:10])
print("n_windows dist:", d.n_windows.describe().to_dict())
print("width/height:", d.width.nunique(), d.height.nunique(), d.width.value_counts().head(5).to_dict())
