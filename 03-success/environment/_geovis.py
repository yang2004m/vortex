import sys, json, pandas as pd
from pathlib import Path
sys.path.insert(0, r"D:\success\GeoAurora-VL\src")
from common import load_config
from geometry.geometry_extractor import extract_crop_geometry, crop_from_box
from visualization.geometry_overlay import save_geometry_panel
cfg={"geometry":load_config("geometry.yaml")}
ann=pd.read_csv(r"D:\success\aurora_qwen_embedding_study\data\annotations\annotated_images.csv")
out=Path(r"D:\success\GeoAurora-VL\figures\geometry_vis"); out.mkdir(parents=True, exist_ok=True)
for i in [0,2,4]:
    r=ann.iloc[i]; crop,mask=crop_from_box(r["path"], json.loads(r["box_xyxy"]))
    res=extract_crop_geometry(crop,cfg,mask,return_debug=True)
    save_geometry_panel(res.debug, out/f"{r['image_id']}.png", title=f"{r['image_id']} q_g={res.q_g:.2f}")
    print("saved", r["image_id"])
