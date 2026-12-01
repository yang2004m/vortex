"""Hard-negative mining (Phase 3) — only ever inside the training folds.

Mining rules
------------
1. The candidate pool is restricted to windows of **reliable negative images**
   (whole-image non-vortex label) that fall in the current outer-train fold.
2. Within that pool we rank by the frozen / adapted semantic score and keep the
   top fraction: these are the "high semantic similarity but no vortex" patches.
3. Regions of vortex images that were never annotated are never used, not even
   for mining; they are only recorded as unverified high-similarity candidates.

The function returns the mined rows plus an audit table with the score, the
source image and the label provenance.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def mine_hard_negatives(candidates: pd.DataFrame, scores: np.ndarray,
                        fold: int, fraction: float = 0.5,
                        mode: str = "hard") -> Tuple[pd.DataFrame, Dict]:
    df = candidates.copy()
    df["sem_score"] = scores
    neg_pool = df[(df["label"] == 0) & (df["outer_fold"] != fold)]
    if neg_pool.empty:
        return neg_pool, {"mode": mode, "n_pool": 0}
    if mode == "random":
        rng = np.random.default_rng(20261113 + fold)
        mined = neg_pool.sample(n=max(1, int(len(neg_pool) * fraction)), random_state=int(rng.integers(1e6)))
    elif mode == "hard":
        thr = neg_pool["sem_score"].quantile(1 - fraction)
        mined = neg_pool[neg_pool["sem_score"] >= thr]
    elif mode == "mixed":
        thr = neg_pool["sem_score"].quantile(1 - fraction / 2)
        hard = neg_pool[neg_pool["sem_score"] >= thr]
        rest = neg_pool.drop(hard.index)
        n_rand = max(1, len(hard))
        mined = pd.concat([hard, rest.sample(n=min(n_rand, len(rest)), random_state=17 + fold)])
    else:
        mined = neg_pool.iloc[:0]
    info = {"mode": mode, "n_pool": int(len(neg_pool)), "n_mined": int(len(mined)),
            "score_threshold": float(mined["sem_score"].min()) if len(mined) else None,
            "mean_score_pool": float(neg_pool["sem_score"].mean()),
            "mean_score_mined": float(mined["sem_score"].mean()) if len(mined) else None,
            "provenance": "reliable non-vortex whole image (directory label), train folds only"}
    return mined, info
