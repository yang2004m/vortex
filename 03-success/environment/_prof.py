import sys, json, cProfile, pstats, io, pandas as pd
sys.path.insert(0, r"D:\success\GeoAurora-VL\src")
from common import load_config
from geometry.geometry_extractor import extract_crop_geometry, crop_from_box
cfg={"geometry":load_config("geometry.yaml")}
ann=pd.read_csv(r"D:\success\aurora_qwen_embedding_study\data\annotations\annotated_images.csv")
r=ann.iloc[0]; crop,mask=crop_from_box(r["path"], json.loads(r["box_xyxy"]))
pr=cProfile.Profile(); pr.enable()
for _ in range(2): extract_crop_geometry(crop,cfg,mask)
pr.disable()
s=io.StringIO(); pstats.Stats(pr,stream=s).sort_stats("cumulative").print_stats(18); print(s.getvalue())
