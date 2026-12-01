"""Low-rank positive-definite metric  M = I + Q diag(a) Q^T.

Q is orthonormal (d × r); a is bounded through ``a = bound * tanh(theta)`` so
that every eigenvalue ``1 + a_j`` stays in ``[1 - bound, 1 + bound]``
(bound < 1 ⇒ positive definite with a controlled condition number).

At ``theta = 0`` the metric is the identity, but the gradient of a score
``(Δv)^T M (Δt)`` with respect to ``theta`` is
``(q_j·Δv)(q_j·Δt)``, which is **not** zero, so the parameters train from the
first step.  ``gradient_check`` verifies this numerically.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from cdg_utils.common import l2


def _orthonormal(d: int, r: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(d, r)))
    return Q.astype(np.float32)


def pca_basis(features: np.ndarray, r: int) -> np.ndarray:
    X = np.asarray(features, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    Q = Vt[:r].T
    if Q.shape[1] < r:
        Q = np.concatenate([Q, _orthonormal(X.shape[1], r - Q.shape[1])], axis=1)
    return np.asarray(Q, dtype=np.float32)


class LowRankMetric(nn.Module):
    def __init__(self, dim: int, r: int = 16, bound: float = 0.95,
                 Q0: Optional[np.ndarray] = None, seed: int = 0):
        super().__init__()
        r = int(min(r, dim))
        self.dim, self.r, self.bound = int(dim), r, float(bound)
        Q = _orthonormal(dim, r, seed) if Q0 is None else np.asarray(Q0, dtype=np.float32)
        self.register_buffer("Q", torch.tensor(Q[:, :r]))
        self.theta = nn.Parameter(torch.zeros(r))

    def scales(self) -> torch.Tensor:
        return self.bound * torch.tanh(self.theta)

    def eigenvalues(self) -> torch.Tensor:
        return 1.0 + self.scales()

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Apply M to the last dimension."""
        x = x.float()
        proj = x @ self.Q
        return x + (proj * self.scales()) @ self.Q.T

    def bilinear(self, dv: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        return (self.apply(dv) * dt).sum(dim=-1)

    # ---- diagnostics ---------------------------------------------------
    def condition_number(self) -> float:
        with torch.no_grad():
            ev = self.eigenvalues()
            return float(ev.max() / ev.min())

    def n_params(self) -> Dict[str, int]:
        return {"spectral": int(self.theta.numel()), "total": int(self.theta.numel())}

    def spectral_penalty(self) -> torch.Tensor:
        return (self.scales() ** 2).sum()


def make_basis(kind: str, dim: int, r: int, visual_diffs: Optional[np.ndarray] = None,
               text_diffs: Optional[np.ndarray] = None, seed: int = 0) -> np.ndarray:
    if kind == "random_orth":
        return _orthonormal(dim, r, seed)
    if kind == "pca_diff":
        if visual_diffs is None or len(visual_diffs) < 2:
            return _orthonormal(dim, r, seed)
        return pca_basis(visual_diffs, r)
    if kind == "joint_diff":
        parts = [x for x in (visual_diffs, text_diffs) if x is not None and len(x) >= 2]
        if not parts:
            return _orthonormal(dim, r, seed)
        return pca_basis(np.vstack(parts), r)
    raise ValueError(kind)


def gradient_check(dim: int = 64, r: int = 8, seed: int = 0) -> Dict[str, float]:
    """Numerically verify that theta receives a non-zero gradient at init."""
    m = LowRankMetric(dim, r, seed=seed)
    rng = np.random.default_rng(seed)
    dv = torch.tensor(l2(rng.normal(size=(16, dim)).astype(np.float32)))
    dt = torch.tensor(l2(rng.normal(size=(16, dim)).astype(np.float32)))
    s = m.bilinear(dv, dt).sum()
    s.backward()
    g = m.theta.grad
    return {"grad_norm": float(g.norm()) if g is not None else 0.0,
            "grad_max": float(g.abs().max()) if g is not None else 0.0,
            "condition_number": m.condition_number()}
