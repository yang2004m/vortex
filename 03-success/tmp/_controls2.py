"""Corrected controls for the text probe.

The earlier "shuffled" control permuted D,E,C,V with ONE permutation, so the
(text <-> region) pairing was never broken. Two things replace it:

C1  constant z  : a single learnable vector shared by every region, same ranking
                  loss, same budget -> the zero-information ceiling of that loss.
S1  rank-shuf   : text permuted across regions, V and TGT untouched.
S2  distill-shuf: text permuted across regions, C untouched.

If E2 (real text) == C1 (no text at all), the text contributed nothing.
"""
import sys
from pathlib import Path

sys.path.insert(0, r"D:/success/tmp")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import _stage12 as S

LOG = []


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def eval_z(z, te):
    s = torch.einsum("nkd,nd->nk", te["V"], z).cpu().numpy()
    recs = []
    for i in range(len(te["IM"])):
        cd = te["CD"][i].cpu().numpy()
        keep = S.select_top5(s[i], cd)
        vals = S.iou(cd[keep], te["GT"][i].cpu().numpy())
        recs.append(dict(image=te["IM"][i], top1=float(vals[0]),
                         best5=float(vals.max()), r53=int(vals.max() >= .3)))
    imgs = {}
    for r in recs:
        imgs.setdefault(r["image"], []).append(r)
    return {k: float(np.mean([np.mean([r[k] for r in rs]) for rs in imgs.values()]))
            for k in ["top1", "best5", "r53"]}


def collapse(z):
    a = z.detach().cpu().numpy()
    M = a @ a.T
    n = len(a)
    off = M[~np.eye(n, dtype=bool)]
    return float(off.mean())


class ConstZ(nn.Module):
    """One vector for all regions: no per-region information whatsoever."""
    def __init__(self, dim=2048):
        super().__init__()
        self.z = nn.Parameter(torch.zeros(dim))

    def forward(self, d, e):
        return F.normalize(self.z.unsqueeze(0).expand(d.shape[0], -1), dim=-1)


def train_model(kind, tr, seed, epochs=300, perm_text=False):
    torch.manual_seed(2000 + seed)
    rng = np.random.default_rng(2000 + seed)
    dev = tr["D"].device
    model = ConstZ().to(dev) if kind == "const" else S.TextProbe().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)

    D, E, C, V, TGT = tr["D"], tr["E"], tr["C"], tr["V"], tr["TGT"]
    if perm_text:                       # break ONLY the text<->region pairing
        p = torch.tensor(rng.permutation(len(D)), device=dev)
        D, E = D[p], E[p]
    n = len(D)
    nb = (n + 7) // 8
    for ep in range(1, epochs + 1):
        idx = torch.tensor(rng.permutation(n), device=dev)
        tot = 0.0
        for st in range(0, n, 8):
            b = idx[st:st + 8]
            opt.zero_grad()
            z = model(D[b], E[b])
            if kind == "distill":
                loss = (1 - (z * C[b]).sum(-1)).mean()
            else:
                s = torch.einsum("nkd,nd->nk", V[b], z)
                loss = -(TGT[b] * F.log_softmax(s, -1)).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            tot += loss.item()
    return model


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = S.to_dev(S.load_split("train"), dev)
    te = S.to_dev(S.load_split("test"), dev)
    log(f"device={dev}  train={len(tr['IM'])}  test={len(te['IM'])}")

    runs = [("const", False, "C1  constant z, ranking loss  (NO text at all)"),
            ("rank", False, "E2  rank, real text pairing"),
            ("rank", True, "S1  rank, text permuted  (pairing broken)"),
            ("distill", False, "E1  distill, real text pairing"),
            ("distill", True, "S2  distill, text permuted  (pairing broken)")]

    log("")
    log("=" * 100)
    log(f"{'run':<52}{'test b5':>9}{'top1':>8}{'R5@.3':>8}{'z cos':>8}")
    log("=" * 100)
    results = {}
    for kind, perm, name in runs:
        per = []
        for seed in (0, 1):
            m = train_model(kind, tr, seed, 300, perm)
            m.eval()
            with torch.inference_mode():
                z = m(te["D"], te["E"])
            r = eval_z(z, te)
            r["col"] = collapse(z)
            per.append(r)
        mean = {k: float(np.mean([v[k] for v in per])) for k in per[0]}
        results[name] = mean
        log(f"{name:<52}{mean['best5']:>9.4f}{mean['top1']:>8.4f}"
            f"{mean['r53']:>8.3f}{mean['col']:>8.3f}")

    log("=" * 100)
    e2 = results["E2  rank, real text pairing"]["best5"]
    c1 = results["C1  constant z, ranking loss  (NO text at all)"]["best5"]
    s1 = results["S1  rank, text permuted  (pairing broken)"]["best5"]
    log(f"E2 - C1 (real text vs no text)      = {e2-c1:+.4f}   <- does text add anything?")
    log(f"E2 - S1 (real vs broken pairing)    = {e2-s1:+.4f}   <- is the pairing learnable?")
    log("")
    log(f"reference: A frozen={S.REF['A']}  D geometry={S.REF['D']}  "
        f"B perfect-text={S.REF['B']}  C pool-ceiling={S.REF['C']}")
    Path(r"D:/success/tmp/stage12_controls2.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
