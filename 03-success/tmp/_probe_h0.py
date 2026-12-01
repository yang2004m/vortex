import sys, json, ast
from pathlib import Path
import numpy as np, pandas as pd, torch
torch.set_num_threads(4)
H = Path(r"D:\success\AuroraAlign-HVRG")
sys.path.insert(0, str(H / "src"))
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C

idx, emb = C.load_candidates()
win = C.ImageWindows(idx)
folds = C.folds()
run = H / "runs" / "cloud_seed0_review_20261115" / "results" / "d8_scores"
scores = {f: np.load(sorted(run.glob(f"fold{f}_seed0_*.npz"))[0])["scores"] for f in range(5)}

images = [str(i) for i in C.load_images("A")["image_id"]]
res = {}
for iid in images:
    f = int(folds[iid]); rows = win.rows(iid)
    res[iid] = C.topk_boxes(win.boxes(iid), scores[f][rows], k=5, iou=0.3)

gt = C.gt_boxes()
ref = pd.read_csv(H / "runs" / "seed0_box_review_20261115" / "predictions.csv")
ref["image_id"] = ref.image_id.astype(str)

for method in ["H0", "H7"]:
    n = ok = 0; maxd = 0.0; fails = []; per_fold = {f: [0, 0] for f in range(5)}
    for iid, (b, s) in res.items():
        g = ref[(ref.method == method) & (ref.image_id == iid)]
        if not len(g):
            fails.append((iid, "missing")); continue
        rb = np.array(ast.literal_eval(g.selected_boxes.iloc[0]), float)
        rs = np.array(ast.literal_eval(g.selected_scores.iloc[0]), float)
        n += 1
        same = rb.shape == np.asarray(b).shape and np.allclose(rb, np.asarray(b, float), atol=1e-6)
        d = float(np.max(np.abs(rs - np.asarray(s, float)))) if len(rs) == len(s) else 9.9
        maxd = max(maxd, d)
        per_fold[int(folds[iid])][1] += 1
        if same and d < 1e-3:
            ok += 1; per_fold[int(folds[iid])][0] += 1
        elif len(fails) < 6: fails.append((iid, same, round(d, 4), int(folds[iid])))
    print(method, "images", n, "match", ok, "max|dscore|", f"{maxd:.3e}", "per_fold", per_fold, "fails", fails)

for f in range(5):
    sub = ref[(ref.fold == f)]
    h0 = sub[sub.method == "H0"].set_index("image_id")["selected_boxes"].astype(str)
    h7 = sub[sub.method == "H7"].set_index("image_id")["selected_boxes"].astype(str)
    print("fold", f, "n", len(h0), "H7!=H0 boxes", int((h0 != h7).sum()))

def metrics_from_ref(method):
    preds = {}
    for iid, g in ref[ref.method == method].groupby("image_id"):
        preds[str(iid)] = ([tuple(x) for x in ast.literal_eval(g.selected_boxes.iloc[0])],
                           list(ast.literal_eval(g.selected_scores.iloc[0])))
    return preds

for name, pr in [("ours_H0", res)] + [(m, metrics_from_ref(m)) for m in ["H0", "H7", "gate_learned"]]:
    m = C.localisation_metrics(pr, gt)
    pos = [i for i in pr if i in gt]
    hit5 = np.mean([max(C.iou(b, gt[i]) for b in pr[i][0][:5]) >= .5 for i in pos])
    hit1 = np.mean([C.iou(pr[i][0][0], gt[i]) >= .5 for i in pos])
    # per-fold macro
    macro = {}
    for k in ("recall@5_iou0.5", "recall@1_iou0.5", "mean_best_iou@5"):
        vals = []
        for f in range(5):
            sub = {i: pr[i] for i in pr if int(folds[i]) == f}
            vals.append(np.mean([max(C.iou(b, gt[i]) for b in sub[i][0][:5]) >= .5 for i in sub if i in gt])
                        if k == "recall@5_iou0.5" else
                        (np.mean([C.iou(sub[i][0][0], gt[i]) >= .5 for i in sub if i in gt])
                         if k == "recall@1_iou0.5" else
                         np.mean([max(C.iou(b, gt[i]) for b in sub[i][0][:5]) for i in sub if i in gt])))
        macro[k] = round(float(np.mean(vals)), 4)
    print(name, m, "hit5@0.5", round(float(hit5), 4), "hit1@0.5", round(float(hit1), 4), "macro", macro)
