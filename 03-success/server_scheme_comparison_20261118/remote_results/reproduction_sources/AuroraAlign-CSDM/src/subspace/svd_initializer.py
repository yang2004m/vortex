"""Fold-aware subspace initialisation and persistence.

The common subspace for outer fold ``f`` is estimated **only** from regions whose
image is in the training folds (``fold != f``) and from the fixed text library.
The resulting basis is saved under ``data/subspaces/fold_<f>/`` so every later
phase uses exactly the same matrix.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from csdm_utils.common import P, load_config, save_json


def subspace_dir(fold: int) -> Path:
    p = P()
    d = p["out_emb"].parent / "subspaces" / f"fold_{int(fold)}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def training_rows(regions: np.ndarray, folds: np.ndarray, fold: int) -> np.ndarray:
    return np.where(folds != int(fold))[0]


def build_fold_subspace(V: np.ndarray, T: np.ndarray, folds: np.ndarray, fold: int,
                        method: str, k: int, cfg: Dict, seed: int = 0,
                        save: bool = True) -> Tuple[np.ndarray, Dict]:
    from subspace.shared_projector import build_common_subspace, orthogonality_check

    idx = training_rows(V, folds, fold)
    Vtr = V[idx]
    method_cfg = dict(cfg)
    Uc = build_common_subspace(Vtr, T, method, k, method_cfg, seed=seed + int(fold))
    Uc = np.asarray(Uc, dtype=np.float64)
    info = {"fold": int(fold), "method": method, "k_requested": int(k),
            "k_actual": int(Uc.shape[1]), "n_train_regions": int(len(Vtr)),
            "n_texts": int(T.shape[0]), "seed": int(seed)}
    if Uc.shape[1]:
        chk = orthogonality_check(np.vstack([Vtr, T]), Uc)
        info.update({f"orth_{k2}": v for k2, v in chk.items()})
    if save:
        d = subspace_dir(fold)
        np.save(d / f"Uc_{method}_k{k}.npy", Uc)
        save_json(d / f"Uc_{method}_k{k}.json", info)
    return Uc, info


def load_subspace(fold: int, method: str, k: int) -> Optional[np.ndarray]:
    f = subspace_dir(fold) / f"Uc_{method}_k{k}.npy"
    return np.load(f) if f.exists() else None


def all_methods() -> list:
    return list(load_config("subspace")["statistics"].keys())
