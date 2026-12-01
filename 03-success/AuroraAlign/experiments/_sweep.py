"""Shared sweep driver: train every spec on every outer fold, evaluate, save runs.

Each run is fully determined by (spec, seed).  Model selection (early stopping)
uses only the inner-validation events of that outer fold; the outer test fold is
evaluated once per run and never used for any choice.

Outputs
    results/<phase>/runs.csv                 one row per (config, fold, seed)
    results/<phase>/predictions/<config>_f<fold>_s<seed>.csv   top-5 per test image
    results/<phase>/histories.json           training curves
    checkpoints/<phase>/<config>_f<fold>_s<seed>.pt
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from align_pipeline import AlignSpec, DataHub, evaluate_fold, save_predictions, train_fold  # noqa: E402
from core import all_cfg, logger, paths, save_csv, save_json  # noqa: E402


def _safe(name: str) -> str:
    return name.replace(":", "-").replace("/", "-").replace("\\\\", "-")


def run_sweep(phase: str, specs: List[AlignSpec], seeds: List[int] = (0, 1),
              folds: Optional[List[int]] = None, hub: Optional[DataHub] = None,
              save_ckpt: bool = True, extra_event_filter=None, resume: bool = True) -> pd.DataFrame:
    cfg = all_cfg()
    p = paths(cfg)
    log = logger(f"sweep_{phase}", p["reports"])
    hub = hub or DataHub(cfg)
    folds = folds or sorted(hub.folds["outer_fold"].unique().tolist())
    out = p["results"] / phase
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    runs_csv = out / "runs.csv"
    rows, histories = [], {}
    done = set()
    if resume and runs_csv.exists():
        prev = pd.read_csv(runs_csv)
        rows = prev.to_dict("records")
        done = {(r["config"], int(r["fold"]), int(r["seed"])) for _, r in prev.iterrows()}
        log.info("resume: %d runs already present", len(done))
    for spec in specs:
        for fold in folds:
            for seed in seeds:
                s = copy.deepcopy(spec)
                s.seed = seed
                if (s.name, fold, seed) in done:
                    continue
                t0 = time.perf_counter()
                bundle, info = train_fold(hub, s, fold, log)
                if extra_event_filter is not None:
                    hub_fold_events = extra_event_filter(fold, seed)
                test = evaluate_fold(hub, bundle, fold, "test")
                inner = evaluate_fold(hub, bundle, fold, "inner_val")
                dt = time.perf_counter() - t0
                row = {"config": s.name, "fold": fold, "seed": seed, "adapter": s.adapter,
                       "codes": s.codes, "hard_neg": s.hard_neg, "preserve": s.preserve,
                       "consistency": s.consistency, "seconds": round(dt, 2),
                       **{f"test_{k}": v for k, v in test.items()},
                       **{f"inner_{k}": v for k, v in inner.items()}}
                params = info.get("params") or {}
                row.update({"params_total": int(params.get("total", params.get("logreg_coef", 0)) or 0),
                            "n_train_regions": info.get("n_train_regions"),
                            "n_train_events": info.get("n_train_events"),
                            "best_epoch": info.get("best_epoch"),
                            "model_type": info.get("model_type"),
                            "mining_mode": (info.get("mining") or {}).get("mode"),
                            "n_mined": (info.get("mining") or {}).get("n_mined")})
                rows.append(row)
                histories[f"{s.name}|f{fold}|s{seed}"] = info.get("history", [])
                if save_ckpt and info.get("model_type") == "adapter":
                    ck = p["checkpoints"] / phase
                    ck.mkdir(parents=True, exist_ok=True)
                    torch.save({"state_dict": bundle["model"].state_dict(),
                                "spec": s.__dict__,
                                "proto": bundle["proto"].state_dict() if bundle.get("proto") else None},
                               ck / f"{_safe(s.name)}_f{fold}_s{seed}.pt")
                try:
                    save_predictions(hub, bundle, fold, out / "predictions" /
                                     f"{_safe(s.name)}_f{fold}_s{seed}.csv")
                except OSError as exc:
                    log.warning("prediction file skipped for %s: %s", s.name, exc)
                log.info("%s fold=%d seed=%d: R@5@0.3=%.3f R@5@0.5=%.3f FPR=%.3f (%.1fs)",
                         s.name, fold, seed, test.get("recall@5_iou0.3", np.nan),
                         test.get("recall@5_iou0.5", np.nan), test.get("fpr", np.nan), dt)
                save_csv(runs_csv, pd.DataFrame(rows).to_dict("records"))
    df = pd.DataFrame(rows)
    save_csv(runs_csv, df.to_dict("records"))
    save_json(out / "histories.json", histories)
    return df


