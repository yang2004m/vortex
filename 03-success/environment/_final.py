import pandas as pd, numpy as np, json
pd.set_option("display.width",250)
R=r"D:\success\GeoAurora-VL\results"
d=pd.read_csv(R+r"\phase5_refinement\refinement_details.csv")
t=d[(d.split=="test")&d.iou_gt_before.notna()]
print("test rows",len(t),"images",t.image_id.nunique())
print(t.sort_values("iou_gt_before").head(8)[["image_id","iou_gt_before","iou_gt_after","refined","choice"]].to_string(index=False))
print("\nbest:"); print(t.sort_values("iou_gt_before").tail(5)[["image_id","iou_gt_before","iou_gt_after"]].to_string(index=False))
c=pd.read_csv(R+r"\phase3_fusion\confound_controls.csv"); print("\nconfound test:"); print(c[c.split=="test"].to_string(index=False))
m=pd.read_csv(R+r"\phase5_refinement\endtoend_metrics.csv"); print("\nendtoend test:"); print(m[m.split=="test"][["system","recall@1_iou0.3","recall@5_iou0.3","recall@5_iou0.5","recall@5_iou0.75","pointing@1","mean_best_iou@5"]].to_string(index=False))
e=pd.read_csv(R+r"\phase5_refinement\refinement_effect.csv"); print("\nrefinement:", e.to_dict("records"))
s=pd.read_csv(R+r"\phase4_proposals\summary.csv"); print("\nproposal coverage:"); print(s.round(3).to_string(index=False))
