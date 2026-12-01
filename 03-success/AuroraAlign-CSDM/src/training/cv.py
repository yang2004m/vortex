"""Cross-validation orchestration for CSDM: inner-val selection + outer test.

Fairness: identical candidates, folds, optimizer, epoch budget, lr grid and
evaluation code for every method; every hyper-parameter is chosen on the inner
validation events of the same outer fold; the rejection threshold also comes
from the inner validation set.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from csdm_utils.common import P, load_config, save_csv
from evaluation.localize import EvalCache, evaluate_fold, prediction_frame, public_metrics
from training.scorer import Scorer, build_bundle
from training.specs import METHODS
from training.trainer import load_chosen_projection, train_one


def make_scorer(data, out: Dict) -> Scorer:
    tau = float(load_config("model")["scoring"]["temperature"])
    return Scorer(data, build_bundle(out["kind"], out.get("model"), out.get("device")), tau=tau)


def _grid(method: str, cfg: Dict):
    spec = METHODS[method]
    lrs = [float(x) for x in cfg["train"]["lr_grid"]]
    if spec["kind"] == "frozen":
        return [{"lr": 0.0, "lam_a": 0.0, "lam_r": 0.0}]
    if spec["kind"] == "prototype":
        # the non-language prototype head is trained; lr must be searched
        return [{"lr": lr, "lam_a": 0.0, "lam_r": 0.0} for lr in lrs]
    if spec["kind"] == "adapter":
        lam_r_grid = [0.0]
    elif spec.get("variant") in ("D7", "D7s"):
        lam_r_grid = [0.0]
    else:
        lam_r_grid = [float(x) for x in cfg["train"]["lambda_r_grid"]]
    out = []
    for lr in lrs:
        for lam_a in [float(x) for x in cfg["train"]["lambda_a_grid"]]:
            for lam_r in lam_r_grid:
                out.append({"lr": lr, "lam_a": lam_a, "lam_r": lam_r})
    return out


def select_hparams(data, method: str, fold: int, cache: EvalCache,
                   sel_epochs: int = 30, log=None, grid: Optional[list] = None):
    cfg = load_config("training")
    combos = grid or _grid(method, cfg)
    chosen = load_chosen_projection()
    best = {"score": -np.inf, "hp": combos[0], "table": []}
    for hp in combos:
        out = train_one(data, method, fold, seed=0, lr=hp["lr"], lam_a=hp["lam_a"],
                        lam_r=hp["lam_r"], epochs=sel_epochs, eval_every=sel_epochs,
                        patience=sel_epochs, cache=cache, chosen=chosen)
        score = out.get("best_inner", float("nan"))
        best["table"].append({**hp, "inner_score": score, "best_epoch": out["best_epoch"]})
        if np.isfinite(score) and score > best["score"]:
            best = {"score": float(score), "hp": hp, "table": best["table"]}
    if log is not None:
        log.info("%s fold %d: %s (inner %.4f over %d)", method, fold, best["hp"],
                 best["score"], len(combos))
    return best["hp"], best["table"]


def run_cv(data, methods: Sequence[str], folds: Iterable[int], seeds: Sequence[int],
           cache: EvalCache, out_dir: Path, ckpt_dir: Path, tag: str,
           epochs: Optional[int] = None, sel_epochs: int = 30,
           eval_every: int = 10, save_predictions: bool = True,
           save_history: bool = False, log=None) -> pd.DataFrame:
    cfg = load_config("training")
    epochs = int(epochs or cfg["train"]["epochs"])
    rows, hp_rows = [], []
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    chosen = load_chosen_projection()
    for method in methods:
        for fold in folds:
            hp, table = select_hparams(data, method, int(fold), cache, sel_epochs, log)
            for t in table:
                hp_rows.append({"tag": tag, "method": method, "fold": int(fold), **t,
                                "chosen": int(t == hp)})
            for seed in seeds:
                t0 = time.time()
                out = train_one(data, method, int(fold), int(seed), lr=hp["lr"],
                                lam_a=hp["lam_a"], lam_r=hp["lam_r"], epochs=epochs,
                                eval_every=eval_every,
                                patience=int(cfg["train"]["early_stop_patience"]),
                                cache=cache, save_ckpt=True, ckpt_dir=ckpt_dir,
                                chosen=chosen)
                sc = make_scorer(data, out)
                val = evaluate_fold(data, sc, int(fold), "inner_val", cache)
                thr = val.get("threshold")
                test = evaluate_fold(data, sc, int(fold), "test", cache, threshold=thr)
                res = public_metrics(test)
                res.update({"method": method, "fold": int(fold), "seed": int(seed),
                            "lr": hp["lr"], "lam_a": hp["lam_a"], "lam_r": hp["lam_r"],
                            "best_epoch": out.get("best_epoch"),
                            "n_params": out.get("n_params", {}).get("total", 0),
                            "n_train_pairs": out.get("n_pairs", 0),
                            "variant": out.get("variant"),
                            "secs": round(time.time() - t0, 1), "tag": tag})
                rows.append(res)
                if log is not None:
                    log.info("%s f%d s%d | R@5@0.5=%.4f IoU=%.4f FPR=%.3f",
                             method, fold, seed, res.get("recall@5_iou0.5", float("nan")),
                             res.get("mean_best_iou@5", float("nan")),
                             res.get("fpr", float("nan")))
                if save_predictions:
                    pd_dir = out_dir / "predictions" / method
                    pd_dir.mkdir(parents=True, exist_ok=True)
                    df = prediction_frame(data, sc, int(fold), cache, threshold=thr)
                    df.to_csv(pd_dir / f"fold{fold}_seed{seed}.csv", index=False,
                              encoding="utf-8-sig")
                if save_history and out.get("history"):
                    hd = out_dir / "history" / method
                    hd.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(out["history"]).to_csv(
                        hd / f"fold{fold}_seed{seed}.csv", index=False, encoding="utf-8-sig")
    runs = pd.DataFrame(rows)
    save_csv(out_dir / f"runs_{tag}.csv", runs)
    if hp_rows:
        save_csv(out_dir / f"hparam_{tag}.csv", hp_rows)
    return runs


def summarise(runs: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    agg = runs.groupby("method")[list(metrics)].agg(["mean", "std", "count"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.round(4).reset_index()


def load_checkpoint(data, method: str, fold: int, seed: int, ckpt_dir: Path,
                    chosen: Optional[Dict] = None) -> Dict:
    from models.adapters import build_model
    from models.csdm import CSDM
    from subspace.svd_initializer import build_fold_subspace

    spec = METHODS[method]
    cfgm = load_config("model")
    f = Path(ckpt_dir) / method / f"fold{fold}_seed{seed}.pt"
    ck = torch.load(f, map_location="cpu", weights_only=True)
    chosen = chosen or load_chosen_projection()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec["kind"] == "adapter":
        model = build_model(spec["adapter"], dim=data.region_z.shape[1],
                            hidden=int(cfgm["adapter"]["hidden"]),
                            dropout=float(cfgm["adapter"]["dropout"]),
                            gamma_init=float(cfgm["adapter"]["gamma_init"]))
    elif spec["kind"] == "prototype":
        model = build_model("prototype", dim=data.region_z.shape[1],
                            hidden=int(cfgm["adapter"]["hidden"]),
                            dropout=float(cfgm["adapter"]["dropout"]),
                            gamma_init=float(cfgm["adapter"]["gamma_init"]),
                            init_pos=torch.tensor(data.text_t[data.pos_cols].mean(0)),
                            init_neg=torch.tensor(data.text_t[data.neg_cols].mean(0)))
    else:
        sub = load_config("subspace")["statistics"]
        ch = dict({"method": "C1", "k": 16})
        ch.update(ck.get("chosen") or chosen.get(int(fold)) or {})
        Uc, _ = build_fold_subspace(data.region_z.astype(np.float64),
                                    data.text_t.astype(np.float64), data.fold,
                                    int(fold), ch["method"], int(ch["k"]),
                                    {"mixed_pca": sub["mixed_pca"],
                                     "intersection": sub["intersection"]}, save=False)
        csc = cfgm["csdm"]
        model = CSDM(spec["variant"], Uc, dim=data.region_z.shape[1],
                     hidden=int(csc["residual"]["hidden"]),
                     dropout=float(csc["residual"]["dropout"]),
                     a=float(csc["spectral_scale_a"]),
                     learnable_rank=int(csc["learnable_subspace"]["low_rank"]),
                     anchor_weight=float(csc["learnable_subspace"]["anchor_weight"]),
                     fusion_init=(float(csc["fusion_init_gamma"]),
                                  float(csc["fusion_init_beta"])),
                     fusion_bounds=tuple(csc["fusion_bounds"]))
    model.load_state_dict(ck["state_dict"])
    model.eval().to(dev)
    return {"kind": ("prototype" if spec["kind"] == "prototype" else
                     "csdm" if spec["kind"] == "csdm" else "slva"),
            "model": model, "device": dev, "hparams": ck.get("hparams", {}),
            "best_epoch": ck.get("best_epoch"), "method": method,
            "fold": int(fold), "seed": int(seed), "variant": spec.get("variant")}
