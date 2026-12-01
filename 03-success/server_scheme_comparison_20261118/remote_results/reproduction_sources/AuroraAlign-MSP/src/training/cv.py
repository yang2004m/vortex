"""Cross-validation orchestration: inner-val hyper-parameter search + outer test.

Fairness contract
    * identical candidate set, outer folds, optimizer, epoch budget and
      evaluation code for every method;
    * every hyper-parameter is chosen on the inner-validation events of the
      *same* outer fold, never on the outer test images;
    * image-level rejection thresholds come from the inner-validation events of
      the same fold;
    * all random seeds are run; nothing is cherry-picked.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from evaluation.localize import EvalCache, evaluate_fold, prediction_frame, public_metrics
from msp_utils.common import P, load_config, logger, save_csv
from training.scorer import Scorer, build_bundle
from training.specs import METHODS, grid
from training.trainer import train_one


def make_scorer(data, out: Dict) -> Scorer:
    tau = float(load_config("model")["scoring"]["temperature"])
    return Scorer(data, build_bundle(out["kind"], out.get("model"), out.get("device")), tau=tau)


def select_hparams(data, method: str, fold: int, cache: EvalCache,
                   sel_epochs: int = 30, log=None) -> tuple:
    cfg = load_config("training")
    combos = grid(method, cfg)
    best = {"score": -np.inf, "hp": combos[0], "table": []}
    for hp in combos:
        out = train_one(data, method, fold, seed=0, lr=hp["lr"], lam_p=hp["lam_p"],
                        lam_r=hp["lam_r"], epochs=sel_epochs, eval_every=sel_epochs,
                        patience=sel_epochs, cache=cache)
        score = out.get("best_inner", float("nan"))
        best["table"].append({**hp, "inner_score": score, "best_epoch": out["best_epoch"]})
        if np.isfinite(score) and score > best["score"]:
            best = {"score": float(score), "hp": hp, "table": best["table"]}
    if log is not None:
        log.info("%s fold %d: chosen %s (inner %.4f over %d combos)",
                 method, fold, best["hp"], best["score"], len(combos))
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
    for method in methods:
        for fold in folds:
            if METHODS[method]["kind"] == "frozen":
                hp, table = {"lr": 0.0, "lam_p": 0.0, "lam_r": 0.0}, []
            else:
                hp, table = select_hparams(data, method, int(fold), cache, sel_epochs, log)
                for t in table:
                    hp_rows.append({"tag": tag, "method": method, "fold": int(fold), **t,
                                    "chosen": int(t == hp)})
            for seed in seeds:
                t0 = time.time()
                out = train_one(data, method, int(fold), int(seed), lr=hp["lr"],
                                lam_p=hp["lam_p"], lam_r=hp["lam_r"], epochs=epochs,
                                eval_every=eval_every,
                                patience=int(cfg["train"]["early_stop_patience"]),
                                cache=cache, save_ckpt=True, ckpt_dir=ckpt_dir)
                sc = make_scorer(data, out)
                val = evaluate_fold(data, sc, int(fold), "inner_val", cache)
                thr = val.get("threshold")
                test = evaluate_fold(data, sc, int(fold), "test", cache, threshold=thr)
                res = public_metrics(test)
                res.update({"method": method, "fold": int(fold), "seed": int(seed),
                            "lr": hp["lr"], "lam_p": hp["lam_p"], "lam_r": hp["lam_r"],
                            "best_epoch": out.get("best_epoch"),
                            "n_params": out.get("n_params", {}).get("total", 0),
                            "n_train_pairs": out.get("n_pairs", 0),
                            "secs": round(time.time() - t0, 1), "tag": tag})
                rows.append(res)
                if log is not None:
                    log.info("%s f%d s%d | R@5@0.5=%.4f IoU=%.4f FPR=%.3f",
                             method, fold, seed, res.get("recall@5_iou0.5", float("nan")),
                             res.get("mean_best_iou@5", float("nan")), res.get("fpr", float("nan")))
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
        save_csv(out_dir / f"hparam_selection_{tag}.csv", hp_rows)
    return runs


def summarise(runs: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    """mean/std over folds x seeds, per method."""
    agg = runs.groupby("method")[list(metrics)].agg(["mean", "std", "count"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.round(4).reset_index()


def load_checkpoint(data, method: str, fold: int, seed: int, ckpt_dir: Path) -> Dict:
    """Rebuild a trained bundle from its checkpoint (for post-hoc analysis)."""
    from models.adapters import build_model
    from msp_utils.common import load_config as _lc

    spec = METHODS[method]
    cfgm = _lc("model")["adapter"]
    f = Path(ckpt_dir) / method / f"fold{fold}_seed{seed}.pt"
    ck = torch.load(f, map_location="cpu", weights_only=True)
    init_pos = torch.tensor(data.text_t[data.pos_cols].mean(0))
    init_neg = torch.tensor(data.text_t[data.neg_cols].mean(0))
    model = build_model(spec["kind"], dim=data.region_z.shape[1], hidden=int(cfgm["hidden"]),
                        dropout=float(cfgm["dropout"]), gamma_init=float(cfgm["gamma_init"]),
                        init_pos=init_pos, init_neg=init_neg)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    return {"kind": "prototype" if spec["kind"] == "prototype" else "slva",
            "model": model, "device": dev, "hparams": ck.get("hparams", {}),
            "best_epoch": ck.get("best_epoch"), "method": method,
            "fold": int(fold), "seed": int(seed)}
