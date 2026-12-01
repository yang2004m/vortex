"""Smoke test of the training + evaluation stack (not part of the experiment log)."""
from __future__ import annotations

import sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from data.bundle import load_bundle
from evaluation.localize import EvalCache, evaluate_fold, public_metrics
from msp_utils.common import load_config
from training.scorer import Scorer, build_bundle
from training.trainer import train_one

data = load_bundle(with_candidates=True)
print("bundle ok", data.region_z.shape, data.text_t.shape, "cands", data.candidates.n_candidates())
print("pairs p1 fold0", len(data.pairs["p1"][0][0]), "p2 fold0", len(data.pairs["p2_seed0"][0][0]))

cache = EvalCache(data, load_config("evaluation"))
for method in ["A3"]:
    t0 = time.time()
    out = train_one(data, method, 0, 0, lr=1e-3, lam_p=1.0, epochs=20,
                    eval_every=10, patience=20, cache=cache, verbose=True)
    dt = time.time() - t0
    print(f"{method} trained in {dt:.1f}s best_epoch={out['best_epoch']} inner={out['best_inner']:.4f} params={out['n_params']}")
    sc = Scorer(data, build_bundle("slva", out["model"], out["device"]), tau=0.07)
    res = evaluate_fold(data, sc, 0, "test", cache)
    print({k: v for k, v in public_metrics(res).items() if k.startswith(("recall", "mean_best", "fpr", "region_auc", "threshold", "n_"))})
    hist = out["history"][-1]
    print("last epoch:", {k: round(float(v), 4) for k, v in hist.items() if isinstance(v, (int, float))})
print("SMOKE_OK")
