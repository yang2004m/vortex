import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
torch.set_num_threads(4)
AA = Path(r"D:\success\AuroraAlign")
sys.path.insert(0, str(AA / "Reproducible_Code" / "src"))
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C
from core import all_cfg
from align_pipeline import AlignSpec, DataHub, paths
from models.dual_adapter import DualAdapter

class CodesHub(DataHub):
    def __init__(self, cfg):
        self.cfg = cfg; self.p = paths(cfg); self._load_texts()

hub = CodesHub(all_cfg())
ck = torch.load(AA / "checkpoints" / "phase2" / "P2_dual_f0_s0.pt", map_location="cpu", weights_only=False)
print("ck keys", list(ck.keys()), "spec", ck.get("spec"))
sd = ck["state_dict"]; print("sd keys", list(sd.keys()), "logit", float(sd["logit_scale"]) if "logit_scale" in sd else None)
spec = AlignSpec(**{k: v for k, v in ck["spec"].items() if k in AlignSpec.__dataclass_fields__})
model = DualAdapter(dim=2048, hidden=spec.hidden, dropout=spec.dropout,
                    image_side=spec.adapter in ("dual", "image"),
                    text_side=spec.adapter in ("dual", "text"),
                    learnable_temperature=("logit_scale" in sd))
print(model.load_state_dict(sd, strict=False))
model.eval()
tp, tn = hub.codes(spec)
tp = torch.tensor(np.asarray(tp, np.float32)); tn = torch.tensor(np.asarray(tn, np.float32))
print("codes", tp.shape, tn.shape)

idx, emb = C.load_candidates()
win = C.ImageWindows(idx)
folds = C.folds()
imgs = [str(i) for i in C.load_images("A")["image_id"] if folds[str(i)] == 0]
rows = np.concatenate([win.rows(i) for i in imgs])
z = torch.tensor(emb[rows])
with torch.inference_mode():
    sc = model(z, tp, tn)["score"].numpy()
res = {}
cur = 0
for i in imgs:
    n = len(win.rows(i)); s = sc[cur:cur+n]; cur += n
    res[i] = C.topk_boxes(win.boxes(i), s, k=5, iou=0.3)
ref = pd.read_csv(AA / "results" / "phase2" / "predictions" / "P2_dual_f0_s0.csv")
ref["image_id"] = ref.image_id.astype(str)
ok = 0; md = 0.0; fails = []
for i in imgs:
    g = ref[ref.image_id == i].sort_values("rank")
    rb = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float); rs = g.score.to_numpy(float)
    b, s = res[i]
    same = rb.shape == np.asarray(b).shape and np.allclose(rb, np.asarray(b, float), atol=1e-6)
    d = float(np.max(np.abs(rs - np.asarray(s, float)))) if len(rs) == len(s) else 9.9
    md = max(md, d)
    if same and d < 1e-6: ok += 1
    elif len(fails) < 5: fails.append((i, same, d))
print("P2_dual fold0 seed0 reproduce", ok, "/", len(imgs), "max|d|", md, fails)
gt = C.gt_boxes()
print("metrics", C.localisation_metrics(res, {i: gt[i] for i in imgs if i in gt}))

# SP rows
sp = pd.read_csv(r"D:\success\AuroraAlign-SP\results\phase1\runs.csv")
print(sp.config.unique(), sp.shape)
cols = ["test_recall@5_iou0.3", "test_recall@5_iou0.5", "test_mean_best_iou@5", "test_pointing@1", "test_fpr"]
print(sp.groupby("config")[cols].agg(["mean", "std"]).round(4).to_string())
