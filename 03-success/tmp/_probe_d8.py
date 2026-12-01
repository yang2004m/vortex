import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch
torch.set_num_threads(4)
H = Path(r"D:\success\AuroraAlign-HVRG")
sys.path.insert(0, str(H / "src"))
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C
from models.adapters import ClassPrototypeModel

idx, emb = C.load_candidates()
print("candidates", idx.shape, emb.shape, idx.image_id.nunique())
# HVRG table equality
from data.candidates import load_candidates as hvrg_load
tab = hvrg_load()
print("hvrg cand", tab.idx.shape, tab.emb.shape, tab.images().__len__())
print("same order", tab.idx["patch_id"].tolist() == idx["patch_id"].tolist(), "emb close", np.allclose(tab.emb, emb, atol=1e-5))

run = H / "runs" / "cloud_seed0_review_20261115" / "results" / "d8_scores"
ckdir = Path(r"D:\success\AuroraAlign-CDG\checkpoints\baseline\E3")

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

for f in range(5):
    z = np.load(run / f"fold{f}_seed0_974daf5dd0d4de8d.npz" if f == 0 else run / [p.name for p in run.glob(f"fold{f}_seed0_*.npz")][0], allow_pickle=False)
    js = json.loads([p for p in run.glob(f"fold{f}_seed0_*.json")][0].read_text())
    ck = ckdir / f"fold{f}_seed0.pt"
    s_sha = sha(ck)
    print(f"fold{f}", "npz", z["scores"].shape, "json_ck_sha==local", js["checkpoint_sha256"] == s_sha,
          "sig", str(z["signature"])[:12], "sha", s_sha[:12], "finite", bool(np.isfinite(z["scores"]).all()))
    if f == 0:
        # recompute
        state = torch.load(ck, map_location="cpu", weights_only=True)
        print("state keys", list(state.keys())[:6], "n", len(state))
        hidden, dim = state["image.fc1.weight"].shape
        m = ClassPrototypeModel(dim=dim, hidden=hidden).eval()
        m.load_state_dict(state, strict=True)
        with torch.inference_mode():
            h, pos, neg = m(torch.from_numpy(emb))
            mine = (h @ pos - h @ neg).numpy()
        d = np.abs(mine - z["scores"])
        print("recompute max|d|", float(d.max()), "corr", float(np.corrcoef(mine, z["scores"])[0, 1]))
