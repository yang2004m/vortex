"""Experiment specifications: A0-A8 ablation and the hyper-parameter grids.

Every method is trained with the *same* budget, optimiser, candidate set,
evaluation code and inner-validation protocol.  Only the pairing mechanism,
the adapted side(s) and the optional preservation term differ.
"""
from __future__ import annotations

from typing import Dict, List

METHODS: Dict[str, Dict] = {
    "A0": {"name": "Frozen Qwen", "kind": "frozen", "pairing": None, "text_side": False,
           "preserve": False, "tier": None, "desc": "no training"},
    "A1": {"name": "Original Image Adapter", "kind": "image", "pairing": "p0",
           "text_side": False, "preserve": False, "tier": None,
           "desc": "image-side adapter, all-class pairing"},
    "A2": {"name": "Original Dual Adapter", "kind": "dual", "pairing": "p0",
           "text_side": True, "preserve": False, "tier": None,
           "desc": "image+text adapter, all-class pairing"},
    "A3": {"name": "Selective Image Adapter", "kind": "image", "pairing": "p1",
           "text_side": False, "preserve": False, "tier": None,
           "desc": "image-side adapter, Match-only pairing"},
    "A3h": {"name": "Selective Image Adapter (Silver-High)", "kind": "image", "pairing": "p1",
            "text_side": False, "preserve": False, "tier": ["Silver-High"],
            "desc": "Match-only pairing restricted to Silver-High regions"},
    "A3m": {"name": "Selective Image Adapter (High+Medium)", "kind": "image", "pairing": "p1",
            "text_side": False, "preserve": False, "tier": ["Silver-High", "Silver-Medium"],
            "desc": "Match-only pairing restricted to Silver-High + Silver-Medium regions"},
    "A4": {"name": "Random Image Adapter", "kind": "image", "pairing": "p2",
           "text_side": False, "preserve": False, "tier": None,
           "desc": "count+frequency matched random pairing"},
    "A4u": {"name": "Uniform Random Image Adapter", "kind": "image", "pairing": "p2u",
            "text_side": False, "preserve": False, "tier": None,
            "desc": "count-matched uniform random pairing (excluding true pairs)"},
    "A5": {"name": "Soft Selective Adapter", "kind": "image", "pairing": "p3",
           "text_side": False, "preserve": False, "tier": None,
           "desc": "Match w=1.0 + Partial w=0.25"},
    "A6": {"name": "Selective Dual Adapter", "kind": "dual", "pairing": "p1",
           "text_side": True, "preserve": False, "tier": None,
           "desc": "image+text adapter, Match-only pairing"},
    "A7": {"name": "Selective Dual + Preservation", "kind": "dual", "pairing": "p1",
           "text_side": True, "preserve": True, "tier": None,
           "desc": "as A6 plus per-vector preservation loss"},
    "A8": {"name": "Class Prototype Baseline", "kind": "prototype", "pairing": None,
           "text_side": False, "preserve": False, "tier": None,
           "desc": "learnable non-language class prototypes"},
}

MAIN_METHODS = ["A0", "A1", "A2", "A3", "A3h", "A3m", "A4", "A4u", "A5", "A6", "A7", "A8"]


def pairing_mode(method: str, seed: int) -> str:
    spec = METHODS[method]
    mode = spec["pairing"]
    if mode in ("p2", "p2u"):
        return f"{mode}_seed{int(seed) % 3}"
    return mode


def grid(method: str, training_cfg: Dict) -> List[Dict]:
    """Hyper-parameter grid searched on the inner validation events only."""
    spec = METHODS[method]
    if spec["kind"] == "frozen":
        return [{"lr": 0.0, "lam_p": 0.0, "lam_r": 0.0}]
    lrs = [float(x) for x in training_cfg["train"]["lr_grid"]]
    if spec["pairing"] is None:  # A8: region supervision only
        return [{"lr": lr, "lam_p": 0.0, "lam_r": 0.0} for lr in lrs]
    out = []
    for lr in lrs:
        for lam_p in [float(x) for x in training_cfg["train"]["lambda_p_grid"]]:
            if spec["preserve"]:
                for lam_r in [float(x) for x in training_cfg["train"]["lambda_r_grid"]]:
                    out.append({"lr": lr, "lam_p": lam_p, "lam_r": lam_r})
            else:
                out.append({"lr": lr, "lam_p": lam_p, "lam_r": 0.0})
    return out
