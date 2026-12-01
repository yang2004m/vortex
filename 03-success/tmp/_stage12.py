"""Stage 1/2: train ONLY the text branch, vision fully frozen.

E1 distill : 1 - cos(z, normalize(gt_crop_embedding))     -> can text predict appearance?
E2 rank    : -sum(target * log_softmax((v.z)/0.07))       -> can text pick the right candidate?
E3 shuffle : E1 with (d,e) re-paired to the wrong (c,v)    -> control, must fail

Scoring, NMS (0.5), top-5 and aggregation are the Stage-0 functions, already
validated against the published frozen (0.097331) and oracle (0.476355).
"""
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)

W = Path(r"D:/success")
R = W / "AuroraEvidence-300"
LOG = []
REF = dict(A=0.0973, D=0.3107, B=0.4517, C=0.4764)


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def iou(a, b):
    a = np.asarray(a); b = np.asarray(b)
    lo = np.maximum(a[..., :2], b[..., :2]); hi = np.minimum(a[..., 2:], b[..., 2:])
    inter = np.maximum(hi - lo, 0).prod(-1)
    aa = np.maximum(a[..., 2:] - a[..., :2], 0).prod(-1)
    bb = np.maximum(b[..., 2:] - b[..., :2], 0).prod(-1)
    return inter / np.maximum(aa + bb - inter, 1e-8)


def select_top5(scores, boxes):
    order = np.argsort(-scores)
    keep = []
    for j in order:
        if not keep or np.all(iou(boxes[j], boxes[keep]) < .5):
            keep.append(j)
        if len(keep) == 5:
            break
    return keep


def load_split(key):
    man = json.loads((R / "data/manifest.json").read_text(encoding="utf-8"))
    V, C, D, E, GT, CD, IM, RG, TG = [], [], [], [], [], [], [], [], []
    for x in man[key]:
        z = np.load(R / "cache" / (x["id"].replace("/", "__") + ".npz"))
        v = norm(z["visual"].astype("float32"))
        cand = z["candidates"].astype("float32")
        for k, r in enumerate(x["regions"]):
            gt = z["boxes"][k].astype("float32")
            over = iou(cand, gt)
            t = np.exp((over - over.max()) / 0.07)
            V.append(v); CD.append(cand); GT.append(gt); TG.append(t / t.sum())
            C.append(norm(z["crop_visual"][k]))
            D.append(z["description"][k]); E.append(z["explanation"][k])
            IM.append(x["id"]); RG.append(r["region_id"])
    return dict(V=torch.tensor(np.stack(V)), C=torch.tensor(np.stack(C)),
                D=torch.tensor(np.stack(D)), E=torch.tensor(np.stack(E)),
                GT=torch.tensor(np.stack(GT)), CD=torch.tensor(np.stack(CD)),
                TGT=torch.tensor(np.stack(TG)), IM=IM, RG=RG)


def to_dev(s, dev):
    for k in ["V", "C", "D", "E", "GT", "CD", "TGT"]:
        s[k] = s[k].to(dev)
    return s


class TextProbe(nn.Module):
    """Residual MLP on the text vector. Zero-init -> starts exactly at the frozen baseline."""
    def __init__(self, dim=2048, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        self.fusion = nn.Parameter(torch.tensor(0.))

    def forward(self, d, e):
        base = F.normalize(d + torch.sigmoid(self.fusion) * e, dim=-1)
        return F.normalize(base + self.net(base), dim=-1)


def evaluate(probe, split):
    probe.eval()
    with torch.inference_mode():
        z = probe(split["D"], split["E"])
    s = torch.einsum("nkd,nd->nk", split["V"], z).cpu().numpy()
    z = z.cpu()
    cos_zc = float((z * split["C"].cpu()).sum(-1).mean())
    recs = []
    for i in range(len(split["IM"])):
        cd = split["CD"][i].cpu().numpy()
        keep = select_top5(s[i], cd)
        vals = iou(cd[keep], split["GT"][i].cpu().numpy())
        recs.append(dict(image=split["IM"][i], top1=float(vals[0]),
                         best5=float(vals.max()), r53=int(vals.max() >= .3)))
    imgs = {}
    for r in recs:
        imgs.setdefault(r["image"], []).append(r)
    agg = {k: float(np.mean([np.mean([r[k] for r in rs]) for rs in imgs.values()]))
           for k in ["top1", "best5", "r53"]}
    agg["cos_zc"] = cos_zc
    return agg


def train(mode, tr, seed, epochs, shuffle_pairs=False):
    torch.manual_seed(1000 + seed)
    rng = np.random.default_rng(1000 + seed)
    probe = TextProbe().to(tr["D"].device)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-4, weight_decay=.01)
    V, C, D, E, TGT = tr["V"], tr["C"], tr["D"], tr["E"], tr["TGT"]
    n = len(D)
    if shuffle_pairs:
        perm = torch.tensor(rng.permutation(n), device=D.device)
        D, E, C, V = D[perm], E[perm], C[perm], V[perm]
    nb = (n + 7) // 8
    for ep in range(1, epochs + 1):
        idx = torch.tensor(rng.permutation(n), device=D.device)
        tot = 0.0
        for st in range(0, n, 8):
            b = idx[st:st + 8]
            opt.zero_grad()
            z = probe(D[b], E[b])
            if mode == "distill":
                loss = (1 - (z * C[b]).sum(-1)).mean()
            else:
                s = torch.einsum("nkd,nd->nk", V[b], z)
                loss = -(TGT[b] * F.log_softmax(s, -1)).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.)
            opt.step()
            tot += loss.item()
        if ep % 100 == 0 or ep == epochs:
            log(f"      ep{ep:>3}  loss={tot / nb:.4f}")
    return probe


def main():
    t_all = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device={dev}")
    log(f"reference points:  A frozen={REF['A']}   D geometry={REF['D']}   "
        f"B perfect-text={REF['B']}   C pool-ceiling={REF['C']}")
    tr = to_dev(load_split("train"), dev)
    te = to_dev(load_split("test"), dev)
    log(f"train regions={len(tr['IM'])}  test regions={len(te['IM'])}  "
        f"trainable params={sum(p.numel() for p in TextProbe().parameters())}")

    exps = [("distill", "E1  text -> gt-crop embedding (distill)", False),
            ("rank", "E2  text -> candidate ranking (per-candidate)", False),
            ("distill", "E3  control: shuffled text pairing", True)]

    log("")
    log("=" * 94)
    log(f"{'experiment':<42}{'test b5':>9}{'top1':>8}{'R5@.3':>8}{'cos(z,c)':>10}")
    log("=" * 94)
    for mode, name, shuf in exps:
        per = []
        for seed in (0, 1):
            t0 = time.time()
            p = train(mode, tr, seed, 300, shuf)
            m = evaluate(p, te)
            per.append(m)
            log(f"      seed{seed}: b5={m['best5']:.4f} top1={m['top1']:.4f} "
                f"R5@.3={m['r53']:.3f} cos(z,c)={m['cos_zc']:.4f}  ({time.time()-t0:.0f}s)")
        mean = {k: float(np.mean([v[k] for v in per])) for k in per[0]}
        log(f"{name:<42}{mean['best5']:>9.4f}{mean['top1']:>8.4f}"
            f"{mean['r53']:>8.3f}{mean['cos_zc']:>10.4f}   <= 2-seed mean")
        log("")

    log("=" * 94)
    log("bands:  ~B (0.45) = text has the information, the loss was the bottleneck")
    log("        ~D (0.31) = text adds nothing over a constant geometry prior")
    log("        ~A (0.10) = text cannot be aligned to the frozen visual space at all")
    log(f"total {time.time()-t_all:.0f}s")
    (W / "tmp" / "stage12_probe.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
