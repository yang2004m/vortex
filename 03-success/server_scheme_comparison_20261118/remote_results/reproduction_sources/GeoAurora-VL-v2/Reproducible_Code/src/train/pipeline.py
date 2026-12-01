"""Training pipeline for the v2 cross-modal adapter (Phases 3–6).

Data
    regions.csv (positives x4 contexts, reliable negatives, ignore excluded)
    frozen region embeddings (pos_crop_f*.npy, neg_crop_random.npy)
    frozen augmented views (aug_views.npy) for the consistency term
    frozen AGSE geometry features + q_g for the geometry term

Model selection
    on the validation split only, by localisation Recall@5 (IoU 0.3) of the
    adapted scores on the fixed candidate set — i.e. the actual task metric,
    not the region-level AUC.

Feature flags produce the Phase-8 configurations:
    E0 base            no adapter
    E1 image_side      image projector only
    E2 dual_side       image + text projectors
    E3 +hard           hard-negative weighting
    E4 +consistency    augmented-view consistency
    E5 +geometry       geometry regulariser
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from models.adapter import AdapterConfig, CrossModalAdapter, l2n, param_report
from v2common import l2, load_config, load_text_bank


@dataclass
class RunConfig:
    name: str
    image_side: bool = True
    dual_side: bool = False
    hard_neg: bool = False
    consistency: bool = False
    geometry: bool = False
    loss_type: str = "contrastive"
    epochs: int = 120
    lr: float = 1e-3
    seed: int = 0
    hidden: int = 256
    dropout: float = 0.1
    consistency_weight: float = 0.5
    geometry_weight: float = 0.3
    hard_weight: float = 2.0
    batch_images: int = 24
    pos_factors: tuple = (1.0, 1.25, 1.5, 2.0)
    hard_frac: float = 0.5


CONFIGS: Dict[str, Dict] = {
    "E0_base": {},
    "E1_image_side": {"image_side": True, "dual_side": False},
    "E2_dual_side": {"image_side": True, "dual_side": True},
    "E3_dual_hard": {"image_side": True, "dual_side": True, "hard_neg": True},
    "E4_dual_hard_cons": {"image_side": True, "dual_side": True, "hard_neg": True, "consistency": True},
    "E5_dual_hard_cons_geo": {"image_side": True, "dual_side": True, "hard_neg": True,
                              "consistency": True, "geometry": True},
    # selected on the validation split by the ablation (A3: exact box only, no geometry):
    "E7_selected": {"image_side": True, "dual_side": True, "hard_neg": True,
                    "consistency": True, "geometry": False, "pos_factors": (1.0,)},
}


def load_region_embeddings(cfg) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    regions = pd.read_csv(Path(cfg["project"]["root"]) / "data/regions/regions.csv")
    base = Path(cfg["paths"]["base_emb"]) / "target_crops"
    by_pack: Dict[str, np.ndarray] = {}
    emb = {}
    for f in cfg["regions"]["pos_factors"]:
        idx = pd.read_csv(base / f"pos_crop_f{f}_index.csv")
        arr = np.load(base / f"pos_crop_f{f}.npy")
        for k, (_, r) in enumerate(idx.iterrows()):
            emb[f"pos_{r['image_id']}_f{f}"] = arr[k]
    idx = pd.read_csv(base / "neg_crop_random_index.csv")
    arr = np.load(base / "neg_crop_random.npy")
    for k, (_, r) in enumerate(idx.iterrows()):
        emb[f"neg_{r['image_id']}"] = arr[k]
    regions["has_emb"] = regions["region_id"].isin(emb)
    return regions, emb


def stack_emb(regions: pd.DataFrame, emb: Dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([emb[r] for r in regions["region_id"]]).astype(np.float32)


def load_aug_views(cfg) -> Tuple[pd.DataFrame, np.ndarray]:
    d = Path(cfg["project"]["root"]) / "data" / "embeddings"
    p = d / "aug_views_index.csv"
    if not p.exists():
        return pd.DataFrame(), np.zeros((0, 2048), np.float32)
    return pd.read_csv(p), np.load(d / "aug_views.npy").astype(np.float32)


def train_adapter(cfg, run: RunConfig, regions: pd.DataFrame, emb: Dict[str, np.ndarray],
                  aug_idx: pd.DataFrame, aug_emb: np.ndarray, train_mask: np.ndarray,
                  t_pos: np.ndarray, t_neg: np.ndarray, device: str = "cpu") -> Tuple[CrossModalAdapter, Dict]:
    torch.manual_seed(run.seed)
    np.random.seed(run.seed)
    acfg = AdapterConfig(hidden=run.hidden, dropout=run.dropout, dual_side=run.dual_side,
                         loss_type=run.loss_type, use_geometry=run.geometry,
                         learnable_temperature=True)
    model = CrossModalAdapter(acfg).to(device)
    params = [{"params": model.image_proj.parameters(), "lr": run.lr}]
    if model.text_proj is not None:
        params.append({"params": model.text_proj.parameters(), "lr": run.lr * (cfg["train"]["text_lr_mult"])})
    if model.logit_scale is not None:
        params.append({"params": [model.logit_scale], "lr": run.lr})
    if model.geo_head is not None:
        params.append({"params": model.geo_head.parameters(), "lr": run.lr})
    opt = torch.optim.AdamW(params, weight_decay=cfg["train"]["weight_decay"])

    tp = torch.tensor(t_pos, device=device)
    tn = torch.tensor(t_neg, device=device)
    # --- training rows: positives (all 4 factors) + reliable negatives, train split only
    tr = regions[train_mask & regions["has_emb"]].copy()
    tr = tr[tr["role"].isin(["positive", "negative"])]
    tr = tr[(tr["role"] == "negative") | (tr["factor"].isin(run.pos_factors))]
    tr_emb = stack_emb(tr, emb)
    tr_z = torch.tensor(tr_emb, device=device)
    tr_y = torch.tensor(tr["label"].to_numpy(), device=device)
    w = torch.ones(len(tr), device=device)
    if run.hard_neg:
        sem = tr["base_sem"].to_numpy(float)
        neg_vals = sem[tr["label"].to_numpy() == 0]
        thr = float(np.quantile(neg_vals, 1 - run.hard_frac)) if len(neg_vals) else np.inf
        is_hard = (tr["label"].to_numpy() == 0) & (sem >= thr)
        w = torch.tensor(np.where(is_hard, run.hard_weight, 1.0), dtype=torch.float32, device=device)
    geo_t = tr["winding_M2"].fillna(0.0).to_numpy(np.float32)
    geo_w = np.where(tr["winding_valid"].to_numpy(), tr["q_g"].fillna(0.0).to_numpy(np.float32), 0.0)
    geo_t_t = torch.tensor(geo_t, device=device)
    geo_w_t = torch.tensor(geo_w, device=device)
    # --- augmented views grouped by region
    aug_by_region: Dict[str, int] = {}
    if run.consistency and len(aug_idx):
        aug_idx = aug_idx.reset_index(drop=True)
        pos_aug = aug_idx[aug_idx["region_id"].isin(set(tr["region_id"]))].copy()
        pos_aug["row"] = pos_aug.index
        aug_by_region = pos_aug.groupby("region_id")["row"].apply(list).to_dict()
        aug_z = torch.tensor(aug_emb, device=device)
    else:
        aug_z = None
    region_row = {rid: i for i, rid in enumerate(tr["region_id"])}

    groups = tr["image_id"].to_numpy()
    uniq = np.array(sorted(set(groups)))
    rng = np.random.default_rng(run.seed)
    hist = {"loss": [], "cls": [], "con": [], "geo": []}
    t0 = time.perf_counter()
    for epoch in range(run.epochs):
        rng.shuffle(uniq)
        ep_loss = ep_cls = ep_con = ep_geo = 0.0
        nb = 0
        for i in range(0, len(uniq), run.batch_images):
            imgs = set(uniq[i:i + run.batch_images])
            sel = np.array([k for k, g in enumerate(groups) if g in imgs])
            if len(sel) < 2:
                continue
            z = tr_z[sel]
            y = tr_y[sel]
            wb = w[sel]
            out = model(z, tp, tn)
            loss_cls = model.classification_loss(out["s_pos"], out["s_neg"], y, wb)
            loss = loss_cls
            loss_con = torch.zeros((), device=device)
            if run.consistency and aug_z is not None:
                pairs_a, pairs_v = [], []
                for k, row in enumerate(sel):
                    rid = tr["region_id"].iloc[row]
                    rows = aug_by_region.get(rid, [])
                    if rows:
                        pairs_a.append(k); pairs_v.append(int(rng.choice(rows)))
                if pairs_a and len(pairs_a) >= 2:
                    h_a = out["h"][pairs_a]
                    h_v = model.project_image(aug_z[pairs_v])
                    la = torch.stack([out["s_neg"][pairs_a], out["s_pos"][pairs_a]], dim=1)
                    lv = model.class_scores(h_v, model.project_text(tp), model.project_text(tn))
                    lv = torch.stack([lv[1], lv[0]], dim=1)
                    loss_con = model.consistency_loss(h_a, h_v, la, lv)
                    loss = loss + run.consistency_weight * loss_con
            loss_geo = torch.zeros((), device=device)
            if run.geometry and model.geo_head is not None:
                pos_idx = np.array([k for k, row in enumerate(sel) if tr["label"].iloc[row] == 1])
                if len(pos_idx) >= 2:
                    loss_geo = model.geometry_loss(out["geo_pred"][pos_idx], geo_t_t[sel][pos_idx],
                                                   geo_w_t[sel][pos_idx], out["h"][pos_idx],
                                                   out["s_pos"][pos_idx],
                                                   margin=float(cfg["train"]["geometry_margin"]))
                    loss = loss + run.geometry_weight * loss_geo
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["grad_clip"]))
            opt.step()
            if model.logit_scale is not None:
                with torch.no_grad():
                    model.logit_scale.clamp_(-6.0, 4.0)
            ep_loss += float(loss); ep_cls += float(loss_cls)
            ep_con += float(loss_con); ep_geo += float(loss_geo)
            nb += 1
        if nb:
            hist["loss"].append(ep_loss / nb); hist["cls"].append(ep_cls / nb)
            hist["con"].append(ep_con / nb); hist["geo"].append(ep_geo / nb)
    train_time = time.perf_counter() - t0
    info = {
        "config": asdict(run), "params": param_report(model),
        "train_seconds": round(train_time, 2),
        "n_train_regions": int(len(tr)),
        "n_train_images": int(len(set(groups))),
        "history": hist,
    }
    return model, info


def save_model(model: nn.Module, path: Path, run: RunConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "run": asdict(run)}, path)


def load_model(path: Path, device: str = "cpu") -> Tuple[CrossModalAdapter, Dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    run = ck["run"]
    acfg = AdapterConfig(hidden=run["hidden"], dropout=run["dropout"], dual_side=run["dual_side"],
                         loss_type=run["loss_type"], use_geometry=run["geometry"])
    m = CrossModalAdapter(acfg).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, run


