"""One training run of one method on one outer fold with one seed."""
from __future__ import annotations

import copy
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch

from evaluation.localize import EvalCache, evaluate_fold, public_metrics
from losses.objectives import preservation, region_ce, selective_multipos
from models.adapters import build_model
from msp_utils.common import effective_rank, l2, load_config, pick_device, seed_everything
from training.specs import METHODS, pairing_mode


# ---------------------------------------------------------------------------
def _prepare_training(data, method: str, fold: int, seed: int):
    spec = METHODS[method]
    tr_ev, val_ev = data.inner[int(fold)]
    tr_mask = (data.fold != int(fold)) & np.isin(data.event, list(tr_ev))
    tr_idx = np.where(tr_mask)[0]
    mode = pairing_mode(method, seed) if spec["pairing"] else None
    if mode:
        ri, ti, w = data.pair_arrays(mode, int(fold), tier_filter=spec["tier"], events=tr_ev)
    else:
        ri = ti = w = np.zeros(0)
    return tr_idx, (ri, ti, w), mode


def _pos_tables(ri: np.ndarray, ti: np.ndarray, w: np.ndarray, tr_idx: np.ndarray):
    local = {int(g): i for i, g in enumerate(tr_idx)}
    pos = defaultdict(list)
    for r, t, ww in zip(ri, ti, w):
        if int(r) in local:
            pos[int(r)].append((int(t), float(ww)))
    kmax = max((len(v) for v in pos.values()), default=1)
    return pos, kmax


def _batch_tensors(sel_local: List[int], z_all: torch.Tensor, y_all: torch.Tensor,
                   tr_idx: np.ndarray, pos: Dict, kmax: int,
                   device) -> Dict[str, torch.Tensor]:
    # Build the padded positive tables on the CPU and move them in one shot:
    # per-element assignment on a CUDA tensor would synchronise for every entry.
    B = len(sel_local)
    idx_np = np.full((B, kmax), -1, dtype=np.int64)
    w_np = np.zeros((B, kmax), dtype=np.float32)
    for b, li in enumerate(sel_local):
        plist = pos.get(int(tr_idx[li]), [])
        for k, (t, ww) in enumerate(plist[:kmax]):
            idx_np[b, k] = t
            w_np[b, k] = ww
    sel = torch.as_tensor(sel_local, dtype=torch.long, device=z_all.device)
    return {"z": z_all.index_select(0, sel), "y": y_all.index_select(0, sel),
            "pos_idx": torch.as_tensor(idx_np, device=device),
            "pos_w": torch.as_tensor(w_np, device=device)}


def _monitor(model, kind: str, z: torch.Tensor, texts: torch.Tensor, data,
             pos_cols, neg_cols) -> Dict[str, float]:
    with torch.no_grad():
        if kind == "prototype":
            h, p, n = model(z)
            t = texts
        else:
            h = model.project_image(z)
            t = model.project_text(texts) if model.text is not None else texts
        h_np = h.detach().cpu().numpy()
        t_np = t.detach().cpu().numpy()
        pos = t_np[pos_cols]
        neg = t_np[neg_cols]
        cp, cn = l2(pos.mean(0)), l2(neg.mean(0))
        out = {
            "image_effective_rank": float(effective_rank(h_np)),
            "text_effective_rank": float(effective_rank(t_np)),
            "pos_neg_centroid_cosine": float(cp @ cn),
            "mean_pairwise_image_cosine": float(np.mean(h_np @ h_np.T)),
        }
        sim = h_np @ t_np.T
        if len(pos_cols):
            out["sim_positive_texts_mean"] = float(sim[:, pos_cols].mean())
        if len(neg_cols):
            out["sim_negative_texts_mean"] = float(sim[:, neg_cols].mean())
        return out


# ---------------------------------------------------------------------------
def train_one(data, method: str, fold: int, seed: int, lr: float = 1e-3,
              lam_p: float = 1.0, lam_r: float = 0.0, epochs: int = 80,
              eval_every: int = 10, patience: int = 20,
              cache: Optional[EvalCache] = None, device=None,
              save_ckpt: bool = False, ckpt_dir=None, verbose: bool = False) -> Dict:
    cfg = load_config("training")
    spec = METHODS[method]
    seed_everything(seed)
    import os

    torch.set_num_threads(int(os.environ.get("MSP_TORCH_THREADS", "1")))
    dev = device or pick_device(cfg["train"].get("device", "auto"))
    tr_idx, (ri, ti, w), mode = _prepare_training(data, method, fold, seed)
    pos, kmax = _pos_tables(ri, ti, w, tr_idx)

    z_all = torch.tensor(data.region_z[tr_idx], dtype=torch.float32, device=dev)
    y_all = torch.tensor(data.y[tr_idx], dtype=torch.long, device=dev)
    mon_step = max(1, len(tr_idx) // 128)
    z_mon = z_all[::mon_step]
    texts = torch.tensor(data.text_t, dtype=torch.float32, device=dev)
    pos_cols = data.pos_cols
    neg_cols = data.neg_cols
    neg_mask = np.zeros(data.text_t.shape[0], dtype=bool)
    neg_mask[neg_cols] = True
    neg_mask_t = torch.tensor(neg_mask, device=dev)

    init_pos = texts[pos_cols].mean(0)
    init_neg = texts[neg_cols].mean(0)
    if spec["kind"] == "frozen":
        return {"kind": "frozen", "model": None, "device": dev, "method": method,
                "fold": int(fold), "seed": int(seed), "history": [],
                "best_epoch": -1, "best_inner": float("nan"),
                "hparams": {"lr": 0.0, "lam_p": 0.0, "lam_r": 0.0},
                "n_params": {"total": 0}, "n_train_regions": int(len(tr_idx)),
                "n_pairs": int(len(ri)), "mode": mode}
    model = build_model(spec["kind"], dim=data.region_z.shape[1],
                        hidden=int(load_config("model")["adapter"]["hidden"]),
                        dropout=float(load_config("model")["adapter"]["dropout"]),
                        gamma_init=float(load_config("model")["adapter"]["gamma_init"]),
                        init_pos=init_pos, init_neg=init_neg).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=float(cfg["train"]["weight_decay"]))
    events = np.array(sorted(set(data.event[tr_idx])))
    rng = np.random.default_rng(20261113 + int(seed))
    batch_events = int(cfg["train"]["batch_events"])
    tau = float(load_config("model")["scoring"]["temperature"])
    clip = float(cfg["train"]["grad_clip"])

    history: List[Dict] = []
    best = {"score": -np.inf, "state": None, "epoch": -1, "metrics": None}
    t0 = time.time()
    for epoch in range(int(epochs)):
        model.train()
        ev = events.copy()
        rng.shuffle(ev)
        ep = {"loss": 0.0, "region": 0.0, "selective": 0.0, "pres": 0.0, "n": 0}
        for i in range(0, len(ev), batch_events):
            batch = set(ev[i:i + batch_events])
            sel = [k for k, g in enumerate(tr_idx) if data.event[int(g)] in batch]
            if len(sel) < 2:
                continue
            b = _batch_tensors(sel, z_all, y_all, tr_idx, pos, kmax, dev)
            if spec["kind"] == "prototype":
                h, p, n = model(b["z"])
                s_pos, s_neg = h @ p, h @ n
            else:
                h = model.project_image(b["z"])
                t = model.project_text(texts) if model.text is not None else texts
                pos_proto = torch.nn.functional.normalize(t[pos_cols].mean(0), dim=0)
                neg_proto = torch.nn.functional.normalize(t[neg_cols].mean(0), dim=0)
                s_pos, s_neg = h @ pos_proto, h @ neg_proto
            l_reg = region_ce(s_pos, s_neg, b["y"])
            loss = l_reg
            l_sel = torch.zeros((), device=dev)
            if lam_p > 0 and spec["pairing"] is not None:
                sim = h @ t.T if spec["kind"] != "prototype" else h @ texts.T
                l_sel = selective_multipos(sim, b["pos_idx"], b["pos_w"], neg_mask_t, tau=tau)
                loss = loss + lam_p * l_sel
            l_pres = torch.zeros((), device=dev)
            if lam_r > 0 and spec["kind"] != "prototype":
                l_pres = preservation(h, b["z"])
                loss = loss + lam_r * l_pres
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            ep["loss"] += float(loss); ep["region"] += float(l_reg)
            ep["selective"] += float(l_sel); ep["pres"] += float(l_pres); ep["n"] += 1
        n = max(ep["n"], 1)
        rec = {"epoch": epoch, **{k: v / n for k, v in ep.items() if k != "n"}}
        if epoch % 5 == 0 or epoch == int(epochs) - 1:
            rec.update(_monitor(model, spec["kind"], z_mon, texts, data, pos_cols, neg_cols))
        history.append(rec)

        if (epoch % int(eval_every) == int(eval_every) - 1) or epoch == int(epochs) - 1:
            if cache is None:
                continue
            from training.scorer import Scorer, build_bundle

            kind = "prototype" if spec["kind"] == "prototype" else (
                "slva" if spec["kind"] in ("image", "dual") else "frozen")
            sc = Scorer(data, build_bundle(kind, model, dev), tau=tau)
            res = evaluate_fold(data, sc, fold, "inner_val", cache, with_detection=False)
            r05 = res.get("recall@5_iou0.5", float("nan"))
            miou = res.get("mean_best_iou@5", float("nan"))
            score = (r05 if np.isfinite(r05) else 0.0) + 0.01 * (miou if np.isfinite(miou) else 0.0)
            rec["inner_val_recall@5_iou0.5"] = r05
            rec["inner_val_recall@5_iou0.3"] = res.get("recall@5_iou0.3")
            rec["inner_val_region_auc"] = res.get("region_auc")
            rec["inner_val_mean_best_iou@5"] = miou
            rec["selection_score"] = score
            if score > best["score"]:
                best = {"score": float(score), "epoch": epoch,
                        "state": copy.deepcopy({k: v.detach().cpu()
                                                for k, v in model.state_dict().items()}),
                        "metrics": public_metrics(res)}
            if epoch - best["epoch"] > patience:
                break
        if verbose and epoch % 10 == 0:
            print(f"  [{method} f{fold} s{seed}] ep{epoch} loss={rec['loss']:.4f} "
                  f"region={rec['region']:.4f} sel={rec['selective']:.4f}")
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    out = {"kind": "prototype" if spec["kind"] == "prototype" else "slva",
           "model": model, "device": dev, "method": method, "fold": int(fold),
           "seed": int(seed), "history": history,
           "best_epoch": int(best["epoch"]), "best_inner": float(best["score"]),
           "inner_val_metrics": best["metrics"],
           "hparams": {"lr": float(lr), "lam_p": float(lam_p), "lam_r": float(lam_r)},
           "n_params": model.n_params(), "n_train_regions": int(len(tr_idx)),
           "n_pairs": int(len(ri)), "mode": mode,
           "train_seconds": round(time.time() - t0, 2)}
    if save_ckpt and ckpt_dir is not None:
        import json

        d = ckpt_dir / method
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "method": method, "fold": int(fold),
                    "seed": int(seed), "hparams": out["hparams"],
                    "best_epoch": out["best_epoch"]}, d / f"fold{fold}_seed{seed}.pt")
        (d / f"fold{fold}_seed{seed}.json").write_text(json.dumps(
            {k: out[k] for k in ("method", "fold", "seed", "best_epoch", "best_inner",
                                 "hparams", "n_params", "n_train_regions", "n_pairs",
                                 "mode", "train_seconds")}, indent=2), encoding="utf-8")
    return out
