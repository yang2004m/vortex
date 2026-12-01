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
run = H / "runs" / "cloud_seed0_review_20261115" / "results"
cal = json.loads((run / "phase6" / "calibration.json").read_text())
d8 = {f: np.load(sorted(run.glob(f"d8_scores/fold{f}_seed0_*.npz"))[0])["scores"] for f in range(5)}

zH = np.load(H / "data" / "caption_embeddings" / "patch_H_emb.npz", allow_pickle=True)
print("patch_H ids dtype", zH["image_id"].dtype, "n", len(zH["image_id"]))
keys = list(zip(zH["image_id"].astype(str), zH["proposal_id"].astype(str)))
D = dict(zip(keys, zH["emb"]))
print("unique", len(set(keys)))

tm = pd.read_csv(H / "data" / "manifests" / "text_manifest.csv")
Temb = np.load(H / "data" / "image_embeddings" / "text_emb.npy").astype(np.float32)
Temb = Temb / np.maximum(np.linalg.norm(Temb, axis=1, keepdims=True), 1e-9)
pos = np.where(tm.polarity.to_numpy() == "positive")[0]
neg = np.where(tm.polarity.to_numpy() == "negative")[0]
w = Temb[pos].mean(0) - Temb[neg].mean(0)

props = pd.read_csv(H / "runs" / "corrected_v2" / "data" / "proposal_lists" / "proposals_selected.csv")
by_key = {(str(r.image_id), str(r.patch_id)): int(j) for j, r in idx.iterrows()}
ref = pd.read_csv(H / "runs" / "seed0_box_review_20261115" / "predictions.csv")
ref["image_id"] = ref.image_id.astype(str)

images = [str(i) for i in C.load_images("A")["image_id"]]
# exact H0 scores with base calibration
ok = 0; md = 0.0; fails = []
for iid in images:
    f = int(folds[iid]); rows = win.rows(iid)
    s = (d8[f][rows] - cal[str(f)]["base"]["mean"]) / cal[str(f)]["base"]["scale"]
    b, sc = C.topk_boxes(win.boxes(iid), s, k=5, iou=0.3)
    g = ref[(ref.method == "H0") & (ref.image_id == iid)]
    rs = np.array(ast.literal_eval(g.selected_scores.iloc[0]), float)
    rb = np.array(ast.literal_eval(g.selected_boxes.iloc[0]), float)
    d = float(np.max(np.abs(rs - np.asarray(sc))))
    md = max(md, d)
    if d < 1e-6 and np.allclose(rb, np.asarray(b, float), atol=1e-6): ok += 1
    elif len(fails) < 5: fails.append((iid, d))
print("H0 exact-score match", ok, "/", len(images), "max|d|", md, fails)

# H7 fold1 attempt with legacy H embeddings
prop1 = props[props.evaluation_fold == 1]
pool = {iid: g.sort_values("rank").patch_id.astype(str).tolist() for iid, g in prop1.groupby("image_id")}
imgs1 = [i for i in images if int(folds[i]) == 1]
cal1 = cal["1"]
okb = 0; fails = []; miss = 0
for iid in imgs1:
    rows = win.rows(iid)
    s = (d8[1][rows] - cal1["base"]["mean"]) / cal1["base"]["scale"]
    pos_map = {int(by_key[(iid, k)]): j for j, k in enumerate(pool[iid])}
    for r, j in pos_map.items():
        k = pool[iid][j]
        if (iid, k) not in D:
            miss += 1; continue
        raw = float(D[(iid, k)] @ w)
        s[np.where(rows == r)[0][0]] += 0.5 * (raw - cal1["description"]["H"]["mean"]) / cal1["description"]["H"]["scale"]
    b, sc = C.topk_boxes(win.boxes(iid), s, k=5, iou=0.3)
    g = ref[(ref.method == "H7") & (ref.image_id == iid)]
    rb = np.array(ast.literal_eval(g.selected_boxes.iloc[0]), float)
    if np.allclose(rb, np.asarray(b, float), atol=1e-6): okb += 1
    elif len(fails) < 5: fails.append(iid)
print("H7 fold1 legacy-emb match", okb, "/", len(imgs1), "missing emb", miss, "fails", fails)
