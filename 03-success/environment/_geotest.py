import sys, json, numpy as np, pandas as pd
sys.path.insert(0, r"D:\success\GeoAurora-VL\src")
from common import load_config, load_gray
from geometry.geometry_extractor import extract_crop_geometry, crop_from_box
cfg = {"geometry": load_config("geometry.yaml")}
ann = pd.read_csv(r"D:\success\aurora_qwen_embedding_study\data\annotations\annotated_images.csv")
import time
for i in range(3):
    r = ann.iloc[i]
    crop, mask = crop_from_box(r["path"], json.loads(r["box_xyxy"]))
    t0=time.perf_counter()
    res = extract_crop_geometry(crop, cfg, mask, return_debug=(i==0))
    dt=time.perf_counter()-t0
    print(r["image_id"], f"{dt*1000:.0f} ms", "q_g=%.3f"%res.q_g, "W=%.3f"%res.features.get("winding_abs_W",-1), "kappa=%.4f"%res.features.get("kappa_mean_s2",-1), "npaths=%d"%res.features.get("topo_n_paths",0), res.reason[:60])
if res.debug:
    from visualization.geometry_overlay import save_geometry_panel
    save_geometry_panel(res.debug, __import__("pathlib").Path(r"D:\success\GeoAurora-VL\figures\geometry_debug_T0003.png"))
    print("saved debug")
