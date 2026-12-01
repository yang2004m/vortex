import sys, json, ast
from pathlib import Path
import numpy as np, pandas as pd, torch
torch.set_num_threads(4)
H = Path(r"D:\success\AuroraAlign-HVRG")
sys.path.insert(0, str(H / "src"))
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C

run = H / "runs" / "cloud_seed0_review_20261115" / "results"
cal = json.loads((run / "phase6" / "calibration.json").read_text())
print("cal folds", list(cal)[:5], "keys", list(cal["1"].keys()))
print("fold1 base", {k: v for k, v in cal["1"]["base"].items() if k != "training_images"})
print("fold1 descH", {k: v for k, v in cal["1"]["description"]["H"].items() if k != "training_images"})
print("fold1 n train", len(cal["1"]["training_images"]))

zH = np.load(H / "data" / "caption_embeddings" / "patch_H_emb.npz", allow_pickle=False)
print("patch_H", {k: (v.shape if hasattr(v, 'shape') else v) for k, v in zH.items()})
keys = [(str(a), str(b)) for a, b in zip(zH["image_id"], zH["proposal_id"])]
print("unique", len(set(keys)), "sample", keys[:3])

tm = pd.read_csv(H / "data" / "manifests" / "text_manifest.csv")
Temb = np.load(H / "data" / "image_embeddings" / "text_emb.npy")
Temb = Temb / np.maximum(np.linalg.norm(Temb, axis=1, keepdims=True), 1e-9)
pos = np.where(tm.polarity.to_numpy() == "positive")[0]
neg = np.where(tm.polarity.to_numpy() == "negative")[0]
w = Temb[pos].mean(0) - Temb[neg].mean(0)
marg = zH["emb"] @ w
print("margin stats", float(marg.min()), float(marg.max()), float(marg.mean()))

props = pd.read_csv(H / "runs" / "corrected_v2" / "data" / "proposal_lists" / "proposals_selected.csv")
print("fold1 props images", props[props.evaluation_fold == 1].image_id.nunique(), "rows", (props.evaluation_fold == 1).sum())
# compare prop budgets/image with saved? 
idx, emb = C.load_candidates()
win = C.ImageWindows(idx)
folds = C.folds()
m = props[props.evaluation_fold == 1]
print("budget per image", m.groupby("image_id").size().unique())
# check pool images are test images of fold1
print("pool images all fold1?", all(folds[i] == 1 for i in m.image_id.unique()))
print("patch ids in candidate table?", m.patch_id.isin(set(idx.patch_id)).mean())
