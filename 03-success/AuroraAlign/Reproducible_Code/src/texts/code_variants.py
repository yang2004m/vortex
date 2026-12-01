"""Build de-collapsed variants of every text bank.

Motivation
----------
Phase 1b showed that the pos/neg class centroids of every bank have cosine 0.89–0.95:
the banks are dominated by one "aurora vocabulary" direction, and the class-specific
component is a small residual.  If that shared direction is what limits the text
branch, then removing it (or keeping only the class-difference direction) must
change behaviour measurably.

Variants written for every bank B (12 positives x 12 negatives, 2048-d):
    B_resid     remove the mean of all 24 texts (the shared direction), renormalise
    B_centered  remove the per-class mean, renormalise  (keeps only the class contrast)
    B_wdiff     project onto the single class-difference direction w (rank-1 codes)
    B_split     half of the residual + the difference direction (a middle ground)

All variants are pure linear algebra on the cached Qwen text embeddings: no new
encoder calls, and no image/test information is used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from core import all_cfg, l2, logger, paths, save_csv  # noqa: E402

BANKS = ["T0", "T1", "T2", "T3", "T3b"]


def build(bank: str, pos: np.ndarray, neg: np.ndarray) -> dict:
    pos, neg = l2(pos), l2(neg)
    allv = np.vstack([pos, neg])
    mu = l2(allv.mean(axis=0, keepdims=True))
    resid_pos = l2(pos - (pos @ mu.T) * mu)
    resid_neg = l2(neg - (neg @ mu.T) * mu)

    cp = l2(pos.mean(axis=0, keepdims=True))
    cn = l2(neg.mean(axis=0, keepdims=True))
    cen_pos = l2(pos - (pos @ cp.T) * cp)
    cen_neg = l2(neg - (neg @ cn.T) * cn)

    w = l2(cp - cn)
    w_pos = l2(np.repeat(w, len(pos), axis=0))
    w_neg = l2(np.repeat(-w, len(neg), axis=0))

    split_pos = l2(0.5 * resid_pos + 0.5 * w_pos)
    split_neg = l2(0.5 * resid_neg + 0.5 * w_neg)
    return {
        f"{bank}_resid": (resid_pos, resid_neg),
        f"{bank}_centered": (cen_pos, cen_neg),
        f"{bank}_wdiff": (w_pos, w_neg),
        f"{bank}_split": (split_pos, split_neg),
    }


def main() -> None:
    cfg = all_cfg()
    log = logger("code_variants", paths(cfg)["reports"])
    d = paths(cfg)["out_cache"] / "texts"
    rows = []
    for b in BANKS:
        pos = np.load(d / f"{b}_pos.npy")
        neg = np.load(d / f"{b}_neg.npy")
        variants = build(b, pos, neg)
        for name, (p, n) in variants.items():
            np.save(d / f"{name}_pos.npy", p.astype(np.float32))
            np.save(d / f"{name}_neg.npy", n.astype(np.float32))
            cp = l2(p.mean(axis=0, keepdims=True))
            cn = l2(n.mean(axis=0, keepdims=True))
            rows.append({"variant": name, "bank": b,
                         "centroid_cos_pos_neg": round(float((cp * cn).sum()), 4),
                         "pos_pos_cos": round(float(np.nanmean(p @ p.T - 2 * np.eye(len(p)))), 4),
                         "pos_neg_cos": round(float((p @ n.T).mean()), 4)})
            log.info("%s: centroid cos %.3f", name, float((cp * cn).sum()))
    save_csv(ROOT / "results/phase1c/code_variants.csv", rows)
    print("CODE_VARIANTS_OK")


if __name__ == "__main__":
    main()
