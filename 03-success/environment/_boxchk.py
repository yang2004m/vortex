import pandas as pd, numpy as np
R=r"D:\success\GeoAurora-VL"
b=pd.read_csv(R+r"\data\annotations\box_audit.csv")
print("center offset px: median", round(b.center_offset_px.median(),1), "mean", round(b.center_offset_px.mean(),1))
print("center offset frac: median", round(b.center_offset_frac.median(),3))
print("aspect median", round(b.aspect.median(),2), "p05", round(b.aspect.quantile(.05),2), "p95", round(b.aspect.quantile(.95),2))
print("near_image_border", int(b.near_image_border.sum()), "near_fov_edge", int(b.near_fov_edge.sum()))
print("small box <60:", int((b.box_w<60).sum() | 0), int((b.box_h<60).sum()))
print("aspect abnormal:", int(((b.aspect>2)|(b.aspect<0.5)).sum()))
o=pd.read_csv(R+r"\results\phase0\proposal_oracle.csv")
for s,g in o.groupby("scale"):
    print(s, "frac oracle>=0.5:", round(float((g.oracle_iou>=0.5).mean()),3), "mean", round(float(g.oracle_iou.mean()),3))
q=pd.read_csv(R+r"\reports\..\data\annotations\annotation_review_import.csv")
print(q.quality_flag.value_counts().to_dict())
