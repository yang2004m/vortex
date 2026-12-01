"""A compact trainer that logs representation diagnostics at every epoch.

Used by Phase 0d (collapse dynamics) and later by the TSRP experiments, so that
"when does the collapse happen" and "what does the relation loss change" can be
answered from one code path.

The training objective is identical to AuroraAlign's dual-adapter setup:
weighted cross-entropy over [s-, s+] with the text banks fixed.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sp.common import AURORA, l2  # noqa: E402
from sp.diagnostics import class_structure, cosine_stats, spectrum  # noqa: E402

sys.path.insert(0, str(AURORA / "src"))
from losses.contrastive import align_loss  # noqa: E402
from models.dual_adapter import DualAdapter  # noqa: E402


@dataclass
class TrainSpec:
    name: str = "SP_dual"
    adapter: str = "dual"          # frozen | image | text | dual
    codes: str = "T0"
    epochs: int = 120
    lr: float = 1e-3
    hidden: int = 256
    dropout: float = 0.1
    seed: int = 0
    batch_images: int = 24
    weight_decay: float = 5e-4
    hard_neg: bool = False
    # TSRP (Phase 2)
    lambda_rel: float = 0.0
    rel_variant: str = "full"      # full | intra | topk | ranking
    topk: int = 4
    lambda_pres: float = 0.0
    device: str = "auto"


def _dev(spec: TrainSpec):
    return torch.device("cuda" if (spec.device == "auto" and torch.cuda.is_available())
                        or spec.device == "cuda" else "cpu")


def text_diagnostics(pos: np.ndarray, neg: np.ndarray) -> Dict[str, float]:
    p, n = pos.astype(np.float64), neg.astype(np.float64)
    out = {}
    out.update({f"pos_pos_{k}": v for k, v in cosine_stats(p).items()})
    out.update({f"pos_neg_{k}": v for k, v in cosine_stats(p, n, exclude_self=False).items()})
    cs = class_structure(p, n)
    out.update({f"class_{k}": v for k, v in cs.items()})
    sp = spectrum(np.vstack([p, n]), centre=True)
    out["cent_eff_rank"] = sp["eff_rank"]
    out["cent_participation_ratio"] = sp["participation_ratio"]
    out["cent_top1_var"] = sp["top1_var"]
    return out


def region_diagnostics(gt: np.ndarray, ng: np.ndarray) -> Dict[str, float]:
    p, n = gt.astype(np.float64), ng.astype(np.float64)
    out = {}
    out.update({f"gt_gt_{k}": v for k, v in cosine_stats(p).items()})
    out.update({f"gt_ng_{k}": v for k, v in cosine_stats(p, n, exclude_self=False).items()})
    cs = class_structure(p, n)
    out.update({f"img_class_{k}": v for k, v in cs.items()})
    sp = spectrum(np.vstack([p, n]), centre=True)
    out["img_cent_eff_rank"] = sp["eff_rank"]
    return out


def train(hub, spec: TrainSpec, fold: int, gt_z: np.ndarray, ng_z: np.ndarray,
          eval_fn=None, log_every: int = 10) -> Tuple[DualAdapter, List[Dict], Dict]:
    """Train on one outer fold; return model, per-epoch diagnostics, and the final state."""
    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    dev = _dev(spec)
    spec_like = type("S", (), {"pos_factors": (1.0, 1.25, 1.5, 2.0), "event_subset": None})()
    tr = hub.region_train(fold, spec_like)
    tr_emb = np.stack([hub.region_emb[r] for r in tr["region_id"]]).astype(np.float32)
    z_all = torch.tensor(tr_emb)
    y_all = torch.tensor(tr["label"].to_numpy(), dtype=torch.long)
    events = tr["date_group"].astype(str).to_numpy()

    t_pos_np, t_neg_np = hub.texts[spec.codes]
    tp = torch.tensor(t_pos_np, device=dev)
    tn = torch.tensor(t_neg_np, device=dev)

    model = DualAdapter(dim=2048, hidden=spec.hidden, dropout=spec.dropout,
                        image_side=spec.adapter in ("dual", "image"),
                        text_side=spec.adapter in ("dual", "text")).to(dev)
    params = []
    if model.image is not None:
        params.append({"params": model.image.parameters(), "lr": spec.lr})
    if model.text is not None:
        params.append({"params": model.text.parameters(), "lr": spec.lr * 0.5})
    if model.logit_scale is not None:
        params.append({"params": [model.logit_scale], "lr": spec.lr})
    opt = torch.optim.AdamW(params, weight_decay=spec.weight_decay)

    # pre-compute the reference (frozen) text relation matrix for TSRP
    with torch.no_grad():
        T0 = torch.tensor(np.vstack([t_pos_np, t_neg_np]), device=dev)
        S0 = T0 @ T0.t()

    history: List[Dict] = []
    ev = np.array(sorted(set(events)))
    for epoch in range(spec.epochs):
        model.train()
        rng.shuffle(ev)
        ep = {"loss": 0.0, "align": 0.0, "rel": 0.0, "pres": 0.0, "n": 0,
              "grad_text": 0.0, "grad_image": 0.0}
        for i in range(0, len(ev), spec.batch_images):
            evs = set(ev[i:i + spec.batch_images])
            sel = np.where(np.isin(events, list(evs)))[0]
            if len(sel) < 2:
                continue
            z = z_all[sel].to(dev)
            y = y_all[sel].to(dev)
            r = model(z, tp, tn)
            loss = align_loss(r["s_pos"], r["s_neg"], y)
            ep["align"] += float(loss)
            if spec.lambda_rel > 0:
                with torch.no_grad():
                    h_t = model.project_text(torch.vstack([tp, tn]))
                S1 = h_t @ h_t.t()
                if spec.rel_variant == "full":
                    mask = ~torch.eye(len(S1), dtype=torch.bool, device=dev)
                    lr_ = ((S1 - S0)[mask] ** 2).mean()
                elif spec.rel_variant == "intra":
                    k = len(tp)
                    m = torch.zeros_like(S1, dtype=torch.bool, device=dev)
                    m[:k, :k] = ~torch.eye(k, dtype=torch.bool, device=dev)
                    m[k:, k:] = ~torch.eye(len(S1) - k, dtype=torch.bool, device=dev)
                    lr_ = ((S1 - S0)[m] ** 2).mean()
                elif spec.rel_variant == "topk":
                    k = len(tp)
                    m = torch.zeros_like(S1, dtype=torch.bool, device=dev)
                    for i in range(len(S1)):
                        if i < k:
                            j = torch.topk(S0[i, :k], min(spec.topk, k - 1)).indices
                        else:
                            j = k + torch.topk(S0[i, k:], min(spec.topk, len(S1) - k - 1)).indices
                        m[i, j] = True
                    lr_ = ((S1 - S0)[m] ** 2).mean()
                elif spec.rel_variant == "ranking":
                    k = len(tp)
                    # same-class neighbours should stay closer than the other class
                    intra = S1[:k, :k][~torch.eye(k, dtype=torch.bool, device=dev)].mean()
                    inter = S1[:k, k:].mean()
                    lr_ = torch.relu(spec.margin_rel - (intra - inter)) if hasattr(spec, "margin_rel") else \
                        torch.relu(0.1 - (intra - inter))
                else:
                    lr_ = torch.zeros((), device=dev)
                loss = loss + spec.lambda_rel * lr_
                ep["rel"] += float(lr_)
            if spec.lambda_pres > 0:
                h = r["h"]
                lp = ((h - l2(z)) ** 2).sum(dim=-1).mean()
                loss = loss + spec.lambda_pres * lp
                ep["pres"] += float(lp)
            opt.zero_grad()
            loss.backward()
            if model.text is not None:
                g = [p.grad.norm().item() for p in model.text.parameters() if p.grad is not None]
                ep["grad_text"] += float(np.mean(g)) if g else 0.0
            if model.image is not None:
                g = [p.grad.norm().item() for p in model.image.parameters() if p.grad is not None]
                ep["grad_image"] += float(np.mean(g)) if g else 0.0
            torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0)
            opt.step()
            if model.logit_scale is not None:
                with torch.no_grad():
                    model.logit_scale.clamp_(-6.0, 4.0)
            ep["loss"] += float(loss); ep["n"] += 1
        n = max(ep["n"], 1)
        row = {"epoch": epoch, **{k: v / n for k, v in ep.items() if k != "n"}}
        # ---- representation diagnostics every epoch ----
        model.eval()
        with torch.no_grad():
            h_t = model.project_text(torch.vstack([tp, tn])).cpu().numpy()
            h_g = model.project_image(torch.tensor(gt_z, device=dev)).cpu().numpy()
            h_n = model.project_image(torch.tensor(ng_z, device=dev)).cpu().numpy()
        row.update({"text_" + k: v for k, v in text_diagnostics(h_t[:len(tp)], h_t[len(tp):]).items()})
        row.update({"region_" + k: v for k, v in region_diagnostics(h_g, h_n).items()})
        if eval_fn is not None and (epoch % log_every == log_every - 1 or epoch == 0):
            m = eval_fn(model)
            row.update({f"val_{k}": v for k, v in m.items()})
        history.append(row)
    return model, history, {"spec": spec.__dict__, "n_train_regions": int(len(tr))}
