"""One training run of one CSDM method on one outer fold with one seed."""
from __future__ import annotations

import copy
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from csdm_utils.common import (effective_rank, l2, load_config, logger, pick_device,
                               save_json, seed_everything)
from evaluation.localize import EvalCache, evaluate_fold, public_metrics
from losses.objectives import preservation, region_ce, selective_multipos
from models.adapters import build_model as build_adapter
from models.csdm import CSDM
from subspace.svd_initializer import build_fold_subspace
from training.specs import METHODS, pairing_mode_for, supervision_modes

CHOSEN_PATH = ROOT_CHOSEN = None


def _chosen_path() -> Path:
    from csdm_utils.common import P
    return P()["out_metadata"] / "chosen_projection.json"


def load_chosen_projection() -> Dict:
    f = _chosen_path()
    if f.exists():
        raw = json.loads(f.read_text(encoding="utf-8"))
        return {int(k): v for k, v in raw.items()}
    return {}


def default_subspace() -> Dict:
    return {"method": "C1", "k": 16, "alpha": 0.5}


# ---------------------------------------------------------------------------
def _prepare_regions(data, fold: int):
    tr_ev, _ = data.inner[int(fold)]
    mask = (data.fold != int(fold)) & np.isin(data.event, list(tr_ev))
    return np.where(mask)[0]


def _pairs_for(data, method: str, fold: int, seed: int):
    spec = METHODS[method]
    modes = []
    pairing = spec.get("pairing")
    if pairing == "p0":
        modes = ["p0"] if spec.get("supervision") != "category_plus_selective" else ["p0", "p1"]
    elif pairing == "p1":
        modes = ["p1"]
    elif pairing == "p2":
        modes = [f"p2_seed{int(seed) % 3}"]
    elif pairing == "joint":
        modes = ["p0", "p1"]
    else:
        modes = []
    out = []
    for mode in modes:
        ri, ti, w = data.pair_arrays(mode, int(fold))
        out.append((ri, ti, w))
    if not out:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    ri = np.concatenate([o[0] for o in out])
    ti = np.concatenate([o[1] for o in out])
    w = np.concatenate([o[2] for o in out])
    keep = np.ones(len(ri), bool)
    seen = set()
    for k, (r, t) in enumerate(zip(ri, ti)):
        key = (int(r), int(t))
        if key in seen:
            keep[k] = False
        else:
            seen.add(key)
    return ri[keep], ti[keep], w[keep]


def _pos_tables(ri, ti, w, tr_idx):
    local = {int(g): i for i, g in enumerate(tr_idx)}
    pos = defaultdict(list)
    for r, t, ww in zip(ri, ti, w):
        if int(r) in local:
            pos[int(r)].append((int(t), float(ww)))
    kmax = max((len(v) for v in pos.values()), default=1)
    return pos, kmax


def _batch_tensors(sel_local, z_all, y_all, tr_idx, pos, kmax, device):
    B = len(sel_local)
    idx_np = np.full((B, kmax), -1, dtype=np.int64)
    w_np = np.zeros((B, kmax), dtype=np.float32)
    for b, li in enumerate(sel_local):
        for k, (t, ww) in enumerate(pos.get(int(tr_idx[li]), [])[:kmax]):
            idx_np[b, k] = t
            w_np[b, k] = ww
    sel = torch.as_tensor(sel_local, dtype=torch.long, device=z_all.device)
    return {"z": z_all.index_select(0, sel), "y": y_all.index_select(0, sel),
            "pos_idx": torch.as_tensor(idx_np, device=device),
            "pos_w": torch.as_tensor(w_np, device=device)}


def _monitor(model, kind: str, variant: str, z, texts, pos_cols, neg_cols, Uc):
    with torch.no_grad():
        if kind == "prototype":
            h, _, _ = model(z)
            t = texts
        else:
            h = model.project_image(z)
            t = model.project_text(texts) if hasattr(model, "project_text") else texts
        h_np = h.detach().cpu().numpy()
        t_np = t.detach().cpu().numpy()
        cp = l2(t_np[pos_cols].mean(0))
        cn = l2(t_np[neg_cols].mean(0))
        out = {"image_effective_rank": float(effective_rank(h_np)),
               "text_effective_rank": float(effective_rank(t_np)),
               "pos_neg_centroid_cosine": float(cp @ cn),
               "mean_pairwise_image_cosine": float(np.mean(h_np @ h_np.T))}
        if Uc is not None and len(Uc):
            proj = h_np @ Uc
            out["common_energy"] = float(np.mean(np.sum(proj ** 2, axis=1)))
        return out


# ---------------------------------------------------------------------------
def build_method_model(data, method: str, fold: int, device, chosen: Dict):
    """Instantiate the model for a method; returns (model, extra_info)."""
    spec = METHODS[method]
    cfgm = load_config("model")
    ad = cfgm["adapter"]
    if spec["kind"] == "adapter":
        model = build_adapter(spec["adapter"], dim=data.region_z.shape[1],
                              hidden=int(ad["hidden"]), dropout=float(ad["dropout"]),
                              gamma_init=float(ad["gamma_init"]))
        return model, {"kind": "adapter", "Uc": None}
    if spec["kind"] == "prototype":
        model = build_adapter("prototype", dim=data.region_z.shape[1],
                              hidden=int(ad["hidden"]), dropout=float(ad["dropout"]),
                              gamma_init=float(ad["gamma_init"]),
                              init_pos=torch.tensor(data.text_t[data.pos_cols].mean(0)),
                              init_neg=torch.tensor(data.text_t[data.neg_cols].mean(0)))
        return model, {"kind": "prototype", "Uc": None}

    sub_cfg = load_config("subspace")["statistics"]
    ch = dict(default_subspace())
    ch.update(chosen.get(int(fold), {}) or {})
    Uc, info = build_fold_subspace(data.region_z.astype(np.float64),
                                   data.text_t.astype(np.float64), data.fold,
                                   int(fold), ch["method"], int(ch["k"]),
                                   {"mixed_pca": sub_cfg["mixed_pca"],
                                    "intersection": sub_cfg["intersection"]},
                                   save=True)
    csc = cfgm["csdm"]
    model = CSDM(spec["variant"], Uc, dim=data.region_z.shape[1],
                 hidden=int(csc["residual"]["hidden"]),
                 dropout=float(csc["residual"]["dropout"]),
                 a=float(csc["spectral_scale_a"]),
                 learnable_rank=int(csc["learnable_subspace"]["low_rank"]),
                 anchor_weight=float(csc["learnable_subspace"]["anchor_weight"]),
                 fusion_init=(float(csc["fusion_init_gamma"]), float(csc["fusion_init_beta"])),
                 fusion_bounds=tuple(csc["fusion_bounds"]))
    info.update({"kind": "csdm", "variant": spec["variant"], "Uc": Uc,
                 "chosen_subspace": ch})
    return model, info


# ---------------------------------------------------------------------------
def train_one(data, method: str, fold: int, seed: int, lr: float = 1e-3,
              lam_a: float = 1.0, lam_r: float = 0.0, epochs: int = 80,
              eval_every: int = 10, patience: int = 20,
              cache: Optional[EvalCache] = None, device=None,
              save_ckpt: bool = False, ckpt_dir=None, chosen: Optional[Dict] = None,
              verbose: bool = False) -> Dict:
    cfg = load_config("training")
    spec = METHODS[method]
    seed_everything(seed)
    torch.set_num_threads(int(os.environ.get("CSDM_TORCH_THREADS", "1")))
    dev = device or pick_device(cfg["train"].get("device", "auto"))
    chosen = chosen or load_chosen_projection()

    tr_idx = _prepare_regions(data, fold)
    ri, ti, w = _pairs_for(data, method, fold, seed) if spec["kind"] != "frozen" else (np.zeros(0),) * 3
    pos, kmax = _pos_tables(ri, ti, w, tr_idx)

    z_all = torch.tensor(data.region_z[tr_idx], dtype=torch.float32, device=dev)
    y_all = torch.tensor(data.y[tr_idx], dtype=torch.long, device=dev)
    mon_step = max(1, len(tr_idx) // 128)
    z_mon = z_all[::mon_step]
    texts = torch.tensor(data.text_t, dtype=torch.float32, device=dev)
    pos_cols, neg_cols = data.pos_cols, data.neg_cols
    neg_mask = np.zeros(data.text_t.shape[0], dtype=bool)
    neg_mask[neg_cols] = True
    neg_mask_t = torch.tensor(neg_mask, device=dev)
    tau = float(load_config("model")["scoring"]["temperature"])

    model, info = build_method_model(data, method, fold, dev, chosen)
    model = model.to(dev)
    Uc = info.get("Uc")

    if spec["kind"] == "frozen" or method == "M0":
        return {"kind": "frozen", "model": None, "device": dev, "method": method,
                "fold": int(fold), "seed": int(seed), "history": [],
                "best_epoch": -1, "best_inner": float("nan"),
                "hparams": {"lr": 0.0, "lam_a": 0.0, "lam_r": 0.0},
                "n_params": {"total": 0}, "n_train_regions": int(len(tr_idx)),
                "n_pairs": 0, "mode": "none", "Uc": Uc, "variant": "M0"}

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=float(cfg["train"]["weight_decay"]))
    events = np.array(sorted(set(data.event[tr_idx])))
    rng = np.random.default_rng(20261114 + int(seed))
    batch_events = int(cfg["train"]["batch_events"])
    clip = float(cfg["train"]["grad_clip"])
    spec_reg_w = float(cfg["train"]["spectral_reg"])

    history: List[Dict] = []
    best = {"score": -np.inf, "state": None, "epoch": -1, "metrics": None}
    t0 = time.time()
    for epoch in range(int(epochs)):
        model.train()
        ev = events.copy()
        rng.shuffle(ev)
        ep = {"loss": 0.0, "region": 0.0, "align": 0.0, "reg": 0.0, "n": 0}
        for i in range(0, len(ev), batch_events):
            batch = set(ev[i:i + batch_events])
            sel = [k for k, g in enumerate(tr_idx) if data.event[int(g)] in batch]
            if len(sel) < 2:
                continue
            b = _batch_tensors(sel, z_all, y_all, tr_idx, pos, kmax, dev)
            if spec["kind"] == "prototype":
                h, p, n = model(b["z"])
                s_pos, s_neg = h @ p, h @ n
                t = texts
            else:
                h = model.project_image(b["z"])
                t = model.project_text(texts)
                pos_proto = torch.nn.functional.normalize(t[pos_cols].mean(0), dim=0)
                neg_proto = torch.nn.functional.normalize(t[neg_cols].mean(0), dim=0)
                s_pos, s_neg = h @ pos_proto, h @ neg_proto
            l_reg = region_ce(s_pos, s_neg, b["y"])
            loss = l_reg
            l_align = torch.zeros((), device=dev)
            if lam_a > 0 and len(ri) and spec["kind"] != "prototype":
                sim = h @ t.T
                l_align = selective_multipos(sim, b["pos_idx"], b["pos_w"], neg_mask_t, tau=tau)
                loss = loss + lam_a * l_align
            l_regu = torch.zeros((), device=dev)
            if lam_r > 0 and spec["kind"] == "csdm":
                l_regu = spec_reg_w * model.regularization() + preservation(h, b["z"])
                loss = loss + lam_r * l_regu
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            ep["loss"] += float(loss); ep["region"] += float(l_reg)
            ep["align"] += float(l_align); ep["reg"] += float(l_regu); ep["n"] += 1
        n = max(ep["n"], 1)
        rec = {"epoch": epoch, **{k: v / n for k, v in ep.items() if k != "n"}}
        if epoch % 5 == 0 or epoch == int(epochs) - 1:
            rec.update(_monitor(model, spec["kind"], spec.get("variant", ""), z_mon, texts,
                                pos_cols, neg_cols, Uc))
        history.append(rec)

        if (epoch % int(eval_every) == int(eval_every) - 1) or epoch == int(epochs) - 1:
            if cache is None:
                continue
            from training.scorer import Scorer, build_bundle

            kind = ("prototype" if spec["kind"] == "prototype" else
                    "csdm" if spec["kind"] == "csdm" else "slva")
            sc = Scorer(data, build_bundle(kind, model, dev), tau=tau)
            res = evaluate_fold(data, sc, fold, "inner_val", cache, with_detection=False)
            r05 = res.get("recall@5_iou0.5", float("nan"))
            miou = res.get("mean_best_iou@5", float("nan"))
            score = (r05 if np.isfinite(r05) else 0.0) + 0.01 * (miou if np.isfinite(miou) else 0.0)
            rec.update({"inner_val_recall@5_iou0.5": r05,
                        "inner_val_recall@5_iou0.3": res.get("recall@5_iou0.3"),
                        "inner_val_mean_best_iou@5": miou,
                        "inner_val_region_auc": res.get("region_auc"),
                        "selection_score": score})
            if score > best["score"]:
                best = {"score": float(score), "epoch": epoch,
                        "state": copy.deepcopy({k: v.detach().cpu()
                                                for k, v in model.state_dict().items()}),
                        "metrics": public_metrics(res)}
            if epoch - best["epoch"] > patience:
                break
        if verbose and epoch % 10 == 0:
            print(f"  [{method} f{fold} s{seed}] ep{epoch} loss={rec['loss']:.4f} "
                  f"align={rec['align']:.4f}")

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    out = {"kind": ("prototype" if spec["kind"] == "prototype" else
                    "csdm" if spec["kind"] == "csdm" else "slva"),
           "model": model, "device": dev, "method": method, "fold": int(fold),
           "seed": int(seed), "history": history,
           "best_epoch": int(best["epoch"]), "best_inner": float(best["score"]),
           "inner_val_metrics": best["metrics"],
           "hparams": {"lr": float(lr), "lam_a": float(lam_a), "lam_r": float(lam_r)},
           "n_params": model.n_params(), "n_train_regions": int(len(tr_idx)),
           "n_pairs": int(len(ri)), "mode": pairing_mode_for(method, seed),
           "variant": spec.get("variant"), "Uc": Uc, "chosen": chosen.get(int(fold)),
           "train_seconds": round(time.time() - t0, 2),
           "map_diagnostics": model.map_diagnostics() if hasattr(model, "map_diagnostics") else {}}
    if save_ckpt and ckpt_dir is not None:
        d = Path(ckpt_dir) / method
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "method": method, "fold": int(fold),
                    "seed": int(seed), "hparams": out["hparams"],
                    "best_epoch": out["best_epoch"], "variant": spec.get("variant"),
                    "chosen": chosen.get(int(fold))}, d / f"fold{fold}_seed{seed}.pt")
        (d / f"fold{fold}_seed{seed}.json").write_text(json.dumps(
            {k: out[k] for k in ("method", "fold", "seed", "best_epoch", "hparams",
                                 "n_params", "n_train_regions", "n_pairs", "mode",
                                 "variant", "map_diagnostics", "train_seconds")},
            indent=2, default=str), encoding="utf-8")
    return out
