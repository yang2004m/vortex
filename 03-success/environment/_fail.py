import pandas as pd, numpy as np, json, sys
sys.path.insert(0,r"D:\success\GeoAurora-VL\src")
from common import load_gray
R=r"D:\success\GeoAurora-VL"
d=pd.read_csv(R+r"\results\phase5_refinement\refinement_details.csv")
ann=pd.read_csv(r"D:\success\aurora_qwen_embedding_study\data\annotations\annotated_images.csv")
gtb={r.image_id:json.loads(r.box_xyxy) for _,r in ann.iterrows()}
paths=dict(zip(ann.image_id,ann.path))
t=d[(d.split=="test")].copy()
# per image best (rank1) row = first occurrence
t1=t.groupby("image_id").first().reset_index()
t1["iou"]=t1.iou_gt_before
worst=t1.sort_values("iou").head(8)
rows=[]
for _,r in worst.iterrows():
    iid=r.image_id; g=load_gray(paths[iid]); gtb_=gtb[iid]
    x0,y0,x1,y1=gtb_
    gt_crop=g[int(y0):int(y1),int(x0):int(x1)]
    b=[r.xmin_before,r.ymin_before,r.xmax_before,r.ymax_before]
    pb=g[int(max(0,b[1])):int(min(440,b[3])),int(max(0,b[0])):int(min(440,b[2]))]
    cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
    rows.append({"image_id":iid,"iou":round(r.iou,3),
      "gt_wh":f"{x1-x0:.0f}x{y1-y0:.0f}","pred_wh":f"{b[2]-b[0]:.0f}x{b[3]-b[1]:.0f}",
      "gt_mean":round(float(gt_crop.mean()),1),"pred_mean":round(float(pb.mean()),1 if pb.size else 0),
      "gt_dist_center":round(float(np.hypot((x0+x1)/2-220,(y0+y1)/2-220)),1),
      "pred_dist_center":round(float(np.hypot(cx-220,cy-220)),1),
      "pred_min_border":round(float(min(b[0],b[1],440-b[2],440-b[3])),1)})
df=pd.DataFrame(rows); print(df.to_string(index=False))
