"""Experiment registry for AuroraAlign-CSDM.

``D*`` are the learnable methods (task table 9.2); ``D2_*`` are the supervision
ablations of task 9.3.  ``M0``-``M6`` are training-free and live in Phase 2.
"""
from __future__ import annotations

from typing import Dict, List

METHODS: Dict[str, Dict] = {
    "D0": {"name": "Original Image Adapter", "kind": "adapter", "adapter": "image",
           "pairing": "p0", "desc": "image-side residual adapter, all-class pairing"},
    "D1": {"name": "Original Dual Adapter", "kind": "adapter", "adapter": "dual",
           "pairing": "p0", "desc": "image+text residual adapter, all-class pairing"},
    "D2": {"name": "Fixed Common Subspace + Spectral", "kind": "csdm", "variant": "D2",
           "pairing": "p0", "desc": "fixed Uc, W = I + Uc diag(a tanh q) Uc^T (k params)"},
    "D3": {"name": "Learnable Common Subspace + Spectral", "kind": "csdm", "variant": "D3",
           "pairing": "p0", "desc": "Uc learnable via low-rank perturbation + QR, anchored"},
    "D4": {"name": "Common-Specific Fusion", "kind": "csdm", "variant": "D4",
           "pairing": "p0", "desc": "z' = Norm(gamma Pc z + beta (I-Pc) z), 2 scalars"},
    "D5": {"name": "Shared Mapping + Image Residual", "kind": "csdm", "variant": "D5",
           "pairing": "p0", "desc": "D2 shared mapping + image-side low-rank residual"},
    "D6": {"name": "Shared Mapping + Dual Residual", "kind": "csdm", "variant": "D6",
           "pairing": "p0", "desc": "D2 shared mapping + image and text residuals"},
    "D7": {"name": "Parameter-Matched Ordinary Adapter", "kind": "csdm", "variant": "D7",
           "pairing": "p0", "desc": "ordinary 1.05M image adapter (same budget as D5)"},
    "D7s": {"name": "Parameter-Matched Rank-1 Map", "kind": "csdm", "variant": "D7s",
            "pairing": "p0", "desc": "rank-1 map with a budget comparable to D2 (<=64 params)"},
    "D8": {"name": "Non-Language Class Prototype", "kind": "prototype", "pairing": None,
           "desc": "learnable non-language class prototypes (strong baseline)"},
    "D2i": {"name": "D2 spectral on images only", "kind": "csdm", "variant": "D2I",
            "pairing": "p0", "desc": "mechanism ablation 12.4: text side frozen"},
    "D2t": {"name": "D2 spectral on text only", "kind": "csdm", "variant": "D2T",
            "pairing": "p0", "desc": "mechanism ablation 12.4: image side frozen"},
    # supervision-source ablations (9.3) on the D2 mapping
    "D2_region": {"name": "D2 + region supervision only", "kind": "csdm", "variant": "D2",
                  "pairing": None, "supervision": "region_only",
                  "desc": "no cross-modal alignment loss"},
    "D2_cat": {"name": "D2 + category-level vision-language", "kind": "csdm", "variant": "D2",
               "pairing": "p0", "supervision": "category",
               "desc": "category-level image-text alignment (same as D2)"},
    "D2_sel": {"name": "D2 + selective morphology", "kind": "csdm", "variant": "D2",
               "pairing": "p1", "supervision": "selective",
               "desc": "Match-only selective pairing"},
    "D2_rand": {"name": "D2 + count-matched random", "kind": "csdm", "variant": "D2",
                "pairing": "p2", "supervision": "random_matched",
                "desc": "count+frequency matched random pairing"},
    "D2_joint": {"name": "D2 + category + selective", "kind": "csdm", "variant": "D2",
                 "pairing": "joint", "supervision": "category_plus_selective",
                 "desc": "category-level plus selective alignment"},
}

MAIN_METHODS = ["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D7s", "D8"]
SUPERVISION_METHODS = ["D2_region", "D2_cat", "D2_sel", "D2_rand", "D2_joint"]


def pairing_mode_for(method: str, seed: int) -> str:
    """Pairing table used by a method (random modes use the seed of the run)."""
    spec = METHODS[method]
    pairing = spec.get("pairing")
    if pairing == "p2":
        return f"p2_seed{int(seed) % 3}"
    if pairing == "p2u":
        return f"p2u_seed{int(seed) % 3}"
    return pairing


def supervision_modes(method: str) -> List[str]:
    spec = METHODS[method]
    mode = spec.get("supervision")
    if mode:
        return [mode]
    if spec.get("pairing") == "p0":
        return ["category"]
    if spec.get("pairing") == "p1":
        return ["selective"]
    return ["region_only"]
