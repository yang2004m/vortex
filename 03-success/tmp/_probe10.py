import sys, pandas as pd, numpy as np
sys.path.insert(0,r"D:\success\predict_boxes_all_schemes\code"); sys.path.insert(0,r"D:\success\GeoAurora-VL\src")
sys.argv=['x']
import importlib
m=importlib.import_module("run_geoa_aurora")
idx,emb = m.cio.load_candidates()
geo = pd.concat([m.cached_geometry(), m.extra_geometry()], ignore_index=True).drop_duplicates("item_id")
idx["sem_score"]=0.0
df = idx.merge(geo, left_on="patch_id", right_on="item_id", how="left", suffixes=("","_g"))
cols = m.geometry_columns(df)
print(len(cols))
# canonical 98 from medium-style frame
geo_m = pd.read_csv(r"D:\success\GeoAurora-VL\results\phase1_geometry\geometry_features_medium.csv")
sem = pd.DataFrame({"patch_id":geo_m.item_id, "xmin":0.0,"ymin":0.0,"xmax":0.0,"ymax":0.0,"sem_score":0.0})
dfm = sem.merge(geo_m.drop(columns=["image_id","set"],errors="ignore"), left_on="patch_id", right_on="item_id", how="left", suffixes=("","_g"))
colsm = m.geometry_columns(dfm)
print("canonical", len(colsm))
print("extra in OOF cols:", sorted(set(cols)-set(colsm)))
print("missing:", sorted(set(colsm)-set(cols)))
print("first 8 OOF:", cols[:8])
print("canonical first 8:", colsm[:8])
print("box coord cols in canonical:", [c for c in colsm if c.startswith(("xmin","ymin","xmax","ymax"))])
