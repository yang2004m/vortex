import sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, r"D:\success\GeoAurora-VL\src")
from common import load_config, load_gray
from proposals.geometry_proposals import geometry_proposals_for_image
cfg = load_config("baseline.yaml"); cfg["geometry"]=load_config("geometry.yaml")
ann = pd.read_csv(r"D:\success\aurora_qwen_embedding_study\data\annotations\annotated_images.csv")
for i in range(3):
    r = ann.iloc[i]; g = load_gray(r["path"])
    t0=time.perf_counter(); props = geometry_proposals_for_image(g, cfg); dt=time.perf_counter()-t0
    print(r["image_id"], f"{dt:.2f}s", len(props), [f"{p.score:.3f}" for p in props[:4]])
