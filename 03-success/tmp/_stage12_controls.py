"""Controls for Stage 1/2. Does any text probe use the text at all?

K1  constant query = mean training crop embedding   (no text, no per-region info)
K2  constant query = mean training text embedding   (no per-region info)
K3  E2 ranking loss with SHUFFLED text pairing      (must match E2 if text is unused)
K4  collapse diagnostic: pairwise cosine among the per-region z vectors
"""
import sys
from pathlib import Path

sys.path.insert(0, r"D:/success/tmp")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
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
    return float(off.mean()), float(off.min()), float(off.max())


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = S.to_dev(S.load_split("train"), dev)
    te = S.to_dev(S.load_split("test"), dev)

    base_tr = F.normalize(tr["D"] + 0.5 * tr["E"], dim=-1)
    base_te = F.normalize(te["D"] + 0.5 * te["E"], dim=-1)

    log(f"device={dev}")
    log(f"raw text pairwise cos (train) = {collapse(base_tr)[0]:.4f}")
    log(f"raw crop  pairwise cos (train) = {collapse(tr['C'])[0]:.4f}")
    log("")

    # ---------- K1 / K2 zero-information constants ----------
    cbar = F.normalize(tr["C"].mean(0), dim=-1)
    tbar = F.normalize(base_tr.mean(0), dim=-1)
    zc = cbar.unsqueeze(0).expand(len(te["IM"]), -1).contiguous()
    zt = tbar.unsqueeze(0).expand(len(te["IM"]), -1).contiguous()
    m1, m2 = eval_z(zc, te), eval_z(zt, te)
    log("=" * 90)
    log(f"{'query':<46}{'best5':>9}{'top1':>8}{'R5@.3':>8}")
    log("=" * 90)
    log(f"{'A  frozen text (per-region)':<46}{0.0973:>9.4f}{0.0264:>8.4f}{0.025:>8.3f}")
    log(f"{'K1 constant = mean crop emb (NO text)':<46}{m1['best5']:>9.4f}{m1['top1']:>8.4f}{m1['r53']:>8.3f}")
    log(f"{'K2 constant = mean text emb (NO region info)':<46}{m2['best5']:>9.4f}{m2['top1']:>8.4f}{m2['r53']:>8.3f}")
    log(f"{'D  geometry prior':<46}{0.3107:>9.4f}{0.1593:>8.4f}{0.525:>8.3f}")
    log(f"{'B  perfect text = gt crop emb (per-region)':<46}{0.4517:>9.4f}{0.3467:>8.4f}{0.825:>8.3f}")
    log(f"{'C  pool ceiling':<46}{0.4764:>9.4f}")

    # ---------- K3: ranking loss, shuffled pairing ----------
    log("")
    log("=" * 90)
    log("K3  ranking loss with mismatched (text -> region) pairs")
    log("=" * 90)
    for seed in (0, 1):
        p = S.train("rank", tr, seed, 300, shuffle_pairs=True)
        p.eval()
        with torch.inference_mode():
            z = p(te["D"], te["E"])
        m = eval_z(z, te)
        col = collapse(z)
        log(f"  rank-shuffled seed{seed}: best5={m['best5']:.4f} top1={m['top1']:.4f} "
            f"R5@.3={m['r53']:.3f} | z pairwise cos={col[0]:.4f} "
            f"[{col[1]:.3f},{col[2]:.3f}]")

    # ---------- K4: collapse of the real-pairing probes ----------
    log("")
    log("=" * 90)
    log("K4  how much does each probe still depend on the individual text?")
    log("=" * 90)
    log(f"  base text (no probe)              : pairwise cos={collapse(base_te)[0]:.4f}")
    for mode, name in [("distill", "E1  distill (real pairs)"),
                       ("rank", "E2  rank    (real pairs)"),
                       ("distill", "E3  distill (shuffled)")]:
        p = S.train(mode, tr, 0, 300, shuffle_pairs=(name.startswith("E3")))
        p.eval()
        with torch.inference_mode():
            z = p(te["D"], te["E"])
        m = eval_z(z, te)
        col = collapse(z)
        log(f"  {name:<34}: best5={m['best5']:.4f}  pairwise cos={col[0]:.4f} "
            f"[{col[1]:.3f},{col[2]:.3f}]")

    out = Path(r"D:/success/tmp/stage12_controls.txt")
    out.write_text("\n".join(LOG), encoding="utf-8")
    log(f"\nsaved {out}")


if __name__ == "__main__":
    main()
