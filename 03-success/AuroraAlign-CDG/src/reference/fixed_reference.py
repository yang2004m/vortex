"""Fixed visual references (R1 / R1g): candidate-independent by construction.

R1  : per-image mean of all candidate embeddings.
R1g : global mean over the training-fold candidate embeddings.

Because r does not depend on the candidate, ``(v_i - r)^T M Δt`` differs from
``v_i^T M Δt`` by the constant ``-r^T M Δt``; the ranking is *identical*.  This
module exists as a mathematical negative control, not as a new method.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from cdg_utils.common import l2


def image_mean_reference(emb: np.ndarray) -> np.ndarray:
    """Mean of all candidate embeddings of one image (unit-normalised)."""
    return l2(np.asarray(emb, dtype=np.float64).mean(axis=0, keepdims=True))[0]


def global_mean_reference(emb: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    X = np.asarray(emb, dtype=np.float64)
    if mask is not None:
        X = X[mask]
    return l2(X.mean(axis=0, keepdims=True))[0]


def apply_reference(emb: np.ndarray, ref: np.ndarray, variant: str = "raw") -> np.ndarray:
    """Δv = v - r; ``norm`` re-normalises the difference (a *different* score)."""
    E = np.asarray(emb, dtype=np.float64)
    R = np.asarray(ref, dtype=np.float64)
    if R.ndim == 1:
        R = R[None, :]
    d = E - R
    if variant == "norm":
        d = l2(d)
    return d


def reference_coverage(refs: np.ndarray) -> Dict:
    return {"n": int(len(refs)),
            "nonfinite": int((~np.isfinite(refs)).any(axis=1).sum()),
            "norm_mean": float(np.linalg.norm(refs, axis=1).mean())}
