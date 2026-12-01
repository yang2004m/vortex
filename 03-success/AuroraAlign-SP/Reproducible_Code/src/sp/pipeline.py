"""AuroraAlign-SP pipeline: one place that trains a spec on one fold and evaluates it.

Design
------
* Data, candidate table, folds and metrics are reused from AuroraAlign (imported,
  never copied) so that every number is comparable with the upstream reports.
* A spec is a dict-like `Spec` with: adapter sides, code source, TSRP variant and
  lambda, pointwise preservation, epochs, seed.
* Training logs full representation diagnostics every epoch (via
  `src/sp/trainer.py` semantics), early-stops on the inner-validation
  Recall@5(IoU0.3) and never touches the outer test fold for any choice.
"""
from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sp.common import AURORA, bank_texts, l2  # noqa: E402
from sp.diagnostics import class_structure, cosine_stats, spectrum  # noqa: E402
from sp.losses.global_relation import global_relation_loss  # noqa: E402
from sp.losses.intra_relation import intra_relation_loss  # noqa: E402
from sp.losses.neighborhood_relation import neighbourhood_relation_loss  # noqa: E402
from sp.losses.semantic_ranking import ranking_loss  # noqa: E402
from sp.models.sp_model import SPModel, codes_for  # noqa: E402
from sp.relation_graph import build_graph  # noqa: E402

sys.path.insert(0, str(AURORA / "src"))
from align_pipeline import DataHub, evaluate_fold  # noqa: E402
from core import all_cfg as aurora_cfg  # noqa: E402
from losses.contrastive import align_loss  # noqa: E402


@dataclass
class Spec:
    name: str
    adapter: str = "dual"           # frozen | image | text | dual
    codes: str = "T0"               # T0 | mean:T0 | learnable
    rel: str = "none"               # none | global | intra | topk | ranking | combined
    lam_rel: float = 0.0
    lam_pres: float = 0.0
    epochs: int = 120
    lr: float = 1e-3
    hidden: int = 256
    dropout: float = 0.1
    seed: int = 0
    topk: int = 4
    margin: float = 0.1
    batch_images: int = 24

    def key(self) -> str:
        return f"{self.name}|s{self.seed}"


class SPData:
    def __init__(self):
        self.hub = DataHub(aurora_cfg())
        r = self.hub.regions
        gt = r[(r.role == "positive") & (r.factor == 1.0)]
        ng = r[r.role == "negative"]
        self.gt_z = l2(np.stack([self.hub.region_emb[i] for i in gt.region_id]))
        self.ng_z = l2(np.stack([self.hub.region_emb[i] for i in ng.region_id]))
        self.texts = {k: (l2(v[0]), l2(v[1])) for k, v in self.hub.texts.items()}
        # raw description strings, needed to build the auditable relation graph
        self.raw = {}
        for k in list(self.hub.texts):
            try:
                self.raw[k] = bank_texts(k)
            except Exception:
                self.raw[k] = ([], [])
        self.folds = sorted(self.hub.folds["outer_fold"].unique().tolist())

    # ------------------------------------------------------------------
    def region_tensors(self, fold: int) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, pd.DataFrame]:
        stub = type("S", (), {"pos_factors": (1.0, 1.25, 1.5, 2.0), "event_subset": None})()
        tr = self.hub.region_train(fold, stub)
        z = torch.tensor(np.stack([self.hub.region_emb[r] for r in tr.region_id]).astype(np.float32))
        y = torch.tensor(tr["label"].to_numpy(), dtype=torch.long)
        return z, y, tr["date_group"].astype(str).to_numpy(), tr

    def eval_bundle(self, model: SPModel, proto, tp, tn, device="cpu") -> Dict:
        if getattr(model, "adapter", "") == "frozen":
            # the upstream frozen baseline scores with a *raw* logsumexp (no temperature);
            # keep it identical so B0 is comparable with the earlier reports.
            return {"kind": "frozen", "codes": (tp.detach().cpu().numpy(), tn.detach().cpu().numpy())}
        return {"kind": "model", "model": model.net, "proto": proto, "device": device,
                "codes": (tp.to(device), tn.to(device))}


def relation_context(data: SPData, bank: str = "T0") -> Dict:
    p, n = data.texts[bank]
    T = torch.tensor(np.vstack([p, n]))
    S0 = (T @ T.t()).float()
    rp, rn = data.raw.get(bank, ([], []))
    if len(rp) != len(p) or len(rn) != len(n):
        rp = [f"pos_{i}" for i in range(len(p))]
        rn = [f"neg_{i}" for i in range(len(n))]
    graph = build_graph(list(rp) + list(rn))
    return {"S0": S0, "n_pos": len(p), "graph": graph}


def _graph_tensors(graph: List[Dict], device) -> Tuple[torch.Tensor, torch.Tensor]:
    names = sorted({g["group"] for g in graph if g["group"] != "unknown"})
    idx = {n: i for i, n in enumerate(names)}
    groups = torch.tensor([idx.get(g["group"], -1) for g in graph], device=device)
    unknown = groups < 0
    return groups, unknown


def train_fold(data: SPData, spec: Spec, fold: int, device: str = "cpu",
               log_diag: bool = True) -> Tuple[SPModel, Optional[torch.nn.Module], torch.Tensor, torch.Tensor, List[Dict]]:
    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    z_all, y_all, events, tr = data.region_tensors(fold)
    tp, tn, bank = codes_for(spec.codes, data.texts)
    tp, tn = tp.to(device), tn.to(device)
    bank = bank.to(device) if bank is not None else None

    model = SPModel(adapter=spec.adapter, hidden=spec.hidden, dropout=spec.dropout,
                    seed=spec.seed).to(device)
    params = []
    if model.net.image is not None:
        params.append({"params": model.net.image.parameters(), "lr": spec.lr})
    if model.net.text is not None:
        params.append({"params": model.net.text.parameters(), "lr": spec.lr * 0.5})
    if model.net.logit_scale is not None and spec.adapter != "frozen":
        params.append({"params": [model.net.logit_scale], "lr": spec.lr})
    if bank is not None:
        params.append({"params": bank.parameters(), "lr": spec.lr})
    opt = torch.optim.AdamW(params, weight_decay=5e-4) if params else None

    rel_ctx = relation_context(data) if spec.rel != "none" else None
    if rel_ctx is not None:
        rel_ctx["S0"] = rel_ctx["S0"].to(device)
        g, u = _graph_tensors(rel_ctx["graph"], device)
        rel_ctx["groups"], rel_ctx["unknown"] = g, u

    ev = np.array(sorted(set(events)))
    hist: List[Dict] = []
    best = {"score": -1.0, "state": None, "epoch": -1, "proto": None}
    if opt is None:                       # frozen: nothing to train, evaluate once
        model.eval()
        return model, bank, tp, tn, hist
    for epoch in range(spec.epochs):
        model.train()
        if bank is not None:
            bank.train()
        rng.shuffle(ev)
        ep = {"loss": 0.0, "align": 0.0, "rel": 0.0, "pres": 0.0, "n": 0}
        for i in range(0, len(ev), spec.batch_images):
            sel = np.where(np.isin(events, list(ev[i:i + spec.batch_images])))[0]
            if len(sel) < 2:
                continue
            z = z_all[sel].to(device)
            y = y_all[sel].to(device)
            if bank is not None:
                p, n = bank()
            else:
                p, n = tp, tn
            r = model(z, p, n)
            loss = align_loss(r["s_pos"], r["s_neg"], y)
            ep["align"] += float(loss)
            if rel_ctx is not None and spec.lam_rel > 0:
                h_t = model.project_text(torch.vstack([tp, tn]))
                S1 = h_t @ h_t.t()
                if spec.rel == "global":
                    lr_ = global_relation_loss(S1, rel_ctx["S0"])
                elif spec.rel == "intra":
                    lr_ = intra_relation_loss(S1, rel_ctx["S0"], rel_ctx["n_pos"])
                elif spec.rel == "topk":
                    lr_ = neighbourhood_relation_loss(S1, rel_ctx["S0"], k=spec.topk)
                elif spec.rel == "ranking":
                    lr_ = ranking_loss(S1, rel_ctx["groups"], rel_ctx["unknown"], spec.margin)
                elif spec.rel == "combined":
                    lr_ = (intra_relation_loss(S1, rel_ctx["S0"], rel_ctx["n_pos"])
                           + 0.5 * neighbourhood_relation_loss(S1, rel_ctx["S0"], k=spec.topk))
                else:
                    lr_ = torch.zeros((), device=device)
                loss = loss + spec.lam_rel * lr_
                ep["rel"] += float(lr_)
            if spec.lam_pres > 0:
                zt = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                lp = ((r["h"] - zt) ** 2).sum(dim=-1).mean()
                loss = loss + spec.lam_pres * lp
                ep["pres"] += float(lp)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + (list(bank.parameters()) if bank else []), 1.0)
            opt.step()
            if model.net.logit_scale is not None:
                with torch.no_grad():
                    model.net.logit_scale.clamp_(-6.0, 4.0)
            ep["loss"] += float(loss); ep["n"] += 1
        n = max(ep["n"], 1)
        row = {"epoch": epoch, **{k: v / n for k, v in ep.items() if k != "n"}}
        if log_diag:
            model.eval()
            with torch.no_grad():
                h_t = model.project_text(torch.vstack([tp, tn])).cpu().numpy()
            row.update({f"text_{k}": v for k, v in
                        _text_diag(h_t[:len(tp)], h_t[len(tp):]).items()})
        if epoch % 10 == 9 or epoch == 0:
            val = eval_inner(data, model, bank, tp, tn, fold, device)
            row["val_r5_03"] = val.get("recall@5_iou0.3", np.nan)
            if np.isfinite(row["val_r5_03"]) and row["val_r5_03"] > best["score"]:
                best = {"score": float(row["val_r5_03"]), "epoch": epoch,
                        "state": copy.deepcopy(model.state_dict()),
                        "proto": copy.deepcopy(bank.state_dict()) if bank is not None else None}
        hist.append(row)
    if best["state"] is not None:
        model.load_state_dict(best["state"])
        if bank is not None and best["proto"] is not None:
            bank.load_state_dict(best["proto"])
    model.eval()
    return model, bank, tp, tn, hist


def _text_diag(pos: np.ndarray, neg: np.ndarray) -> Dict[str, float]:
    p, n = pos.astype(np.float64), neg.astype(np.float64)
    out = {"pos_pos_mean": float(cosine_stats(p)["mean"]),
           "pos_neg_mean": float(cosine_stats(p, n, exclude_self=False)["mean"])}
    cs = class_structure(p, n)
    out.update({"centroid_cos": cs["centroid_cos"], "fisher": cs["fisher_ratio"],
                "within_pos": cs["within_scatter_pos"]})
    out["eff_rank"] = spectrum(np.vstack([p, n]), centre=True)["eff_rank"]
    return out


def eval_inner(data: SPData, model: SPModel, bank, tp, tn, fold: int, device="cpu") -> Dict:
    bundle = data.eval_bundle(model, bank, tp, tn, device)
    return evaluate_fold(data.hub, bundle, fold, "inner_val")


def eval_test(data: SPData, model: SPModel, bank, tp, tn, fold: int, device="cpu",
              threshold: Optional[float] = None) -> Dict:
    bundle = data.eval_bundle(model, bank, tp, tn, device)
    return evaluate_fold(data.hub, bundle, fold, "test", threshold=threshold)
