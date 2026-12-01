import sys
from pathlib import Path
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import numpy as np, pandas as pd
from PIL import Image
import common_io as C
import render_all as R
A = C.load_images("A"); gt = C.gt_boxes()
r = A[A.has_gt==1].iloc[0]; iid=str(r.image_id)
base = Image.open(r["path"])
boxes = np.array([[60,60,170,170],[110,110,220,220],[20,200,130,310],[200,20,310,130],[150,150,260,260]],float)
sc = np.array([1.9,1.4,0.7,-0.3,-1.1])
im = R.draw_boxes(base, boxes, sc, gt.get(iid))
im.save(r"D:\success\predict_boxes_all_schemes\viz\_test_overlay.jpg", quality=88)
cells=[R.cell(R.draw_boxes(base, boxes, sc, gt.get(iid), width=2, label_scale=2.2), 230, iid)]
g = R.grid(cells, cols=2); g.save(r"D:\success\predict_boxes_all_schemes\viz\_test_grid.jpg", quality=88)
print("OK", im.size, g.size)
