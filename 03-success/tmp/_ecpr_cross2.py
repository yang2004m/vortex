import pandas as pd, numpy as np
a = pd.read_csv(r"D:\success\predict_boxes_all_schemes\preds\AuroraAlign-ECPR_A.csv")
b = pd.read_csv(r"D:\success\predict_boxes_all_schemes\preds\AuroraAlign-CDG_A.csv")
iid="original100_target_T0001"
print("ECPR:\n", a[a.image_id==iid].to_string())
print("\nCDG:\n", b[b.image_id==iid].to_string())
# score correlation on identical boxes
m = a.merge(b, on=["image_id","rank"])
same = m[(np.isclose(m.x0_x,m.x0_y)) & (np.isclose(m.y0_x,m.y0_y)) & (np.isclose(m.x1_x,m.x1_y))]
print("\nmatched-box pairs:", len(same), "corr:", float(np.corrcoef(same.score_x, same.score_y)[0,1]) if len(same)>2 else None)
print("cdg score range", float(b.score.min()), float(b.score.max()))
# top1 box overlap rate
t1a = a[a["rank"]==1].set_index("image_id")[["x0","y0","x1","y1"]]
t1b = b[b["rank"]==1].set_index("image_id")[["x0","y0","x1","y1"]]
j = t1a.join(t1b, lsuffix="_a", rsuffix="_b")
eq = ((j.x0_a==j.x0_b)&(j.y0_a==j.y0_b)&(j.x1_a==j.x1_b)&(j.y1_a==j.y1_b))
print("top1 box equal images:", int(eq.sum()), "/", len(j))
