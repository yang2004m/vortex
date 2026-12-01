import pandas as pd, numpy as np, sys, os, hashlib
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C
d = pd.read_csv(r"D:\success\data_inference\predictions.csv")
d["stem"] = [str(r).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0] for r in d.relative]
dups = d[d.duplicated("stem", keep=False)].sort_values("stem")
print("rows with duplicated stem:", len(dups), "unique stems:", dups.stem.nunique())
print(dups.head(8)[["relative", "stem", "top1_score", "top1_box"]].to_string())
A = C.load_images("A")
bad = ["h_N20061125G214310", "c_N20031222G163212", "h_N20031222G135831", "c_N20051115G062000",
       "c_N20040112G024814", "h_N20061222G130110"]
for iid in bad:
    rels = d[d.stem == iid].relative.tolist()
    print("\n", iid, "rows in data_inference:", len(rels))
    for r in rels:
        print("   ", str(r).encode("ascii", "replace").decode(), float(d[d.relative == r].top1_score.iloc[0]))
    pA = A[A.image_id == iid].path.tolist()
    for p in pA:
        print("    A:", str(p).encode("ascii", "replace").decode())
