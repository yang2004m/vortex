import pandas as pd, numpy as np, sys, json
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C
gt = C.gt_boxes()
print("contract gt n=", len(gt))
man = pd.read_csv(r"D:\success\AuroraAlign-ECPR\data\manifests\region_manifest.csv")
print("ecpr manifest cols", man.columns.tolist(), len(man))
m = man[man.label.astype(int)==1] if "label" in man else man
print("ecpr pos", len(m))
mx=0; n=0
for _,r in m.iterrows():
    iid=str(r.image_id)
    b=np.asarray(json.loads(r.box_xyxy), float)
    if iid in gt:
        n+=1; mx=max(mx, float(np.abs(gt[iid]-b).max()))
print("overlap", n, "max abs diff", mx)
f = pd.read_csv(r"D:\success\AuroraAlign-ECPR\data\splits\fixed_outer_cv.csv")
print("ecpr splits cols", f.columns.tolist(), len(f))
folds = C.folds()
print("contract folds n", len(folds))
d=[(str(a),int(b)) for a,b in zip(f.image_id,f.outer_fold)]
mm=[(i,v,folds.get(i)) for i,v in d if folds.get(i)!=v]
print("fold mismatches:", len(mm), mm[:5])
