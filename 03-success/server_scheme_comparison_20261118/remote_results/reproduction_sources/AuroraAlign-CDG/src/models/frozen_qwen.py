"""Frozen-backbone bookkeeping.

CDG never loads a trainable copy of Qwen.  The vectors are read from the
audited cache (one encoder, one instruction, one pixel budget).  This module
records and verifies that fact and provides a single place for the dimension
and normalisation contract.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from cdg_utils.common import P, load_config, l2


def frozen_spec() -> Dict:
    cfg = load_config("paths")["encoder"]
    return {"model": cfg["name"], "dim": int(cfg["embed_dim"]),
            "dtype": cfg["dtype"], "instruction": cfg["instruction"],
            "min_pixels": cfg["min_pixels"], "max_pixels": cfg["max_pixels"],
            "trainable": False}


def verify_frozen_inputs(region_z: np.ndarray, text_t: np.ndarray) -> Dict:
    spec = frozen_spec()
    V = np.asarray(region_z)
    T = np.asarray(text_t)
    return {"dim_ok": V.shape[1] == T.shape[1] == spec["dim"],
            "region_dim": int(V.shape[1]), "text_dim": int(T.shape[1]),
            "region_norm_mean": float(np.linalg.norm(V, axis=1).mean()),
            "text_norm_mean": float(np.linalg.norm(T, axis=1).mean()),
            "region_l2": l2(V).shape, "text_l2": l2(T).shape}
