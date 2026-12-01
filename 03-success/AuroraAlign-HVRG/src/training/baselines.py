"""Trained baselines E1/E2/E3 under the frozen-feature protocol.

E0  frozen Qwen (no training)
E1  image adapter            (SLVA image side)
E2  dual adapter             (SLVA image + text side)
E3  non-language prototypes  (image adapter + two class prototypes)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

from hvrg_utils.common import l2, pick_device, seed_everything
from evaluation.localize import evaluate_scores
from losses.objectives import logsumexp_class_score, region_ce, selective_multipos
from models.adapters import build_model, l2n


class BaselineScorer:
    def __init__(self, model, kind: str, text_t: np.ndarray, pos_cols: np.ndarray,
                 neg_cols: np.ndarray, tau: float = 0.07, device="cpu"):
        self.model = model
        self.kind = kind
        self.text_t = torch.tensor(np.asarray(text_t, dtype=np.float32), device=device)
        self.pos_cols = torch.tensor(pos_cols, dtype=torch.long, device=device)
        self.neg_cols = torch.tensor(neg_cols, dtype=torch.long, device=device)
        self.tau = float(tau)
        self.device = device

    @torch.no_grad()
    def score_embeddings(self, emb: np.ndarray) -> np.ndarray:
        z = torch.tensor(np.asarray(emb, dtype=np.float32), device=self.device)
        if self.kind == "prototype":
            h, pos, neg = self.model(z)
            return (h @ pos - h @ neg).cpu().numpy()
        h = self.model.project_image(z)
        q = self.model.project_text(self.text_t) if self.kind == "dual" else self.text_t
        sim = h @ q.T
        return logsumexp_class_score(sim, self.pos_cols, self.neg_cols, self.tau).cpu().numpy()


def _build_batch(z_all, y_all, pos_tables, tr_idx, events, batch, neg_mask_t):
    sel = [k for k, g in enumerate(tr_idx) if events[g] in batch]
    if not sel:
        return None
    B = len(sel)
    kmax = max([len(pos_tables[g]) for g in sel] + [1])
    z = np.stack([z_all[g] for g in sel]).astype(np.float32)
    y = np.array([y_all[g] for g in sel], np.int64)
    pos_idx = np.full((B, kmax), -1, np.int64)
    pos_w = np.zeros((B, kmax), np.float32)
    for r, g in enumerate(sel):
        for j, (t, w) in enumerate(pos_tables.get(g, [])[:kmax]):
            pos_idx[r, j] = t
            pos_w[r, j] = w
    return (torch.tensor(z), torch.tensor(y), torch.tensor(pos_idx),
            torch.tensor(pos_w), neg_mask_t)


def train_one(data, kind: str, fold: int, seed: int, lr: float, lam: float,
              epochs: int = 80, eval_every: int = 10, patience: int = 20,
              cache=None, batch_events: int = 8, tau: float = 0.07,
              hidden: int = 256, dropout: float = 0.1, gamma_init: float = 0.1,
              log=None) -> Dict:
    seed_everything(seed)
    device = pick_device("auto")
    tr_ev, val_ev = data.inner[fold]
    tr_idx = np.where((data.fold != fold) & np.isin(data.event, list(tr_ev)))[0]
    z_all = data.region_z[tr_idx]
    y_all = data.y[tr_idx]
    pos_texts = np.where(data.tman["polarity"].to_numpy() == "positive")[0]
    neg_texts = np.where(data.tman["polarity"].to_numpy() == "negative")[0]
    pos_set = set(pos_texts.tolist())
    y_local = {g: int(y_all[i]) for i, g in enumerate(tr_idx)}
    # local index -> text index (p0 pairs cover all positive texts for positive regions)
    pos_tables: Dict[int, list] = {}
    ri, ti, wi = data.pair_arrays("p0", fold)
    global_to_local = {g: k for k, g in enumerate(tr_idx)}
    for r, t, w in zip(ri, ti, wi):
        g = global_to_local.get(int(r))
        if g is None or int(t) not in pos_set:
            continue
        pos_tables.setdefault(g, []).append((int(t), float(w)))
    for g in range(len(tr_idx)):
        pos_tables.setdefault(g, [])

    model = build_model(kind, dim=int(z_all.shape[1]), hidden=hidden, dropout=dropout,
                        gamma_init=gamma_init).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    neg_mask_t = torch.zeros(len(data.tman), dtype=torch.bool, device=device)
    neg_mask_t[torch.tensor(neg_texts, device=device)] = True
    text_all = torch.tensor(data.text_t, dtype=torch.float32, device=device)

    events = data.event
    ev_list = sorted(set(events[tr_idx]))
    rng = np.random.default_rng(seed)
    best = {"score": -1e9, "epoch": -1, "metrics": None, "state": None}
    hist = []
    for ep in range(epochs):
        rng.shuffle(ev_list)
        model.train()
        losses = []
        for k in range(0, len(ev_list), batch_events):
            batch = set(ev_list[k:k + batch_events])
            b = _build_batch(z_all, y_all, pos_tables, tr_idx, events, batch, neg_mask_t)
            if b is None:
                continue
            z_b, y_b, pos_idx, pos_w, neg_mask = [x.to(device) for x in b]
            if kind == "prototype":
                h, pos, neg = model(z_b)
                loss = region_ce(h @ pos, h @ neg, y_b)
            else:
                h = model.project_image(z_b)
                q = model.project_text(text_all) if kind == "dual" else text_all
                sim = h @ q.T
                s_pos = torch.logsumexp(sim[:, pos_texts] / tau, dim=1)
                s_neg = torch.logsumexp(sim[:, neg_texts] / tau, dim=1)
                loss = region_ce(s_pos, s_neg, y_b)
                if lam > 0:
                    loss = loss + lam * selective_multipos(sim, pos_idx, pos_w, neg_mask, tau)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            sc = BaselineScorer(model, kind, data.text_t, pos_texts, neg_texts, tau, device)
            c = cache.get(fold, "inner_val")
            from evaluation.localize import evaluate_scores
            idx, labels = data.region_arrays(fold, "inner_val")
            rsc = sc.score_embeddings(data.region_z[idx]) if len(idx) else None
            m = evaluate_scores(data, c, fold, "inner_val", cache.cfg["evaluation"],
                                sc.score_embeddings(c["emb"]), region_scores=rsc)
            score = m.get("recall@5_iou0.5", 0) + 0.01 * m.get("mean_best_iou@5", 0)
            hist.append({"epoch": ep, "loss": float(np.mean(losses)), "inner_score": score,
                         **{k: v for k, v in m.items() if not k.startswith("_")}})
            if score > best["score"]:
                best = {"score": float(score), "epoch": ep, "metrics": m,
                        **{"state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}}
            if ep - best["epoch"] > patience:
                break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    return {"model": model, "kind": kind, "fold": fold, "seed": seed,
            "lr": lr, "lam": lam, "best_epoch": int(best["epoch"]),
            "best_inner": best["metrics"], "history": hist,
            "n_params": model.n_params() if hasattr(model, "n_params") else {}}


def evaluate(data, out: Dict, fold: int, split: str, cache, threshold=None,
             tau: float = 0.07) -> Dict:
    pos_texts = np.where(data.tman["polarity"].to_numpy() == "positive")[0]
    neg_texts = np.where(data.tman["polarity"].to_numpy() == "negative")[0]
    sc = BaselineScorer(out["model"], out["kind"], data.text_t, pos_texts, neg_texts,
                        tau, device=next(out["model"].parameters()).device)
    c = cache.get(fold, split)
    idx, labels = data.region_arrays(fold, split)
    rsc = sc.score_embeddings(data.region_z[idx]) if len(idx) else None
    return evaluate_scores(data, c, fold, split, cache.cfg["evaluation"],
                           sc.score_embeddings(c["emb"]), threshold=threshold,
                           region_scores=rsc)

