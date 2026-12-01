"""Torch spectral mappings used by the learnable CSDM variants.

    D2  W = I + Uc diag(a * tanh(q)) Uc^T          (fixed Uc, k learnable params)
    D3  same, but Uc is learnable through a low-rank perturbation + QR anchoring
    D4  z' = Norm(gamma * Pc z + beta * (I - Pc) z)  (shared gamma/beta)

All mappings act on L2-normalised frozen vectors and return L2-normalised
vectors, so the cosine geometry after mapping is well defined.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def l2n(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-9)


def _softplus_inv(x: float) -> float:
    return float(math.log(math.expm1(max(x, 1e-6))))


class SpectralMapping(nn.Module):
    def __init__(self, Uc: np.ndarray, a: float = 0.8):
        super().__init__()
        Uc = np.asarray(Uc, dtype=np.float32)
        self.register_buffer("Uc", torch.tensor(Uc))
        self.a = float(a)
        self.q = nn.Parameter(torch.zeros(Uc.shape[1]))

    def delta(self) -> torch.Tensor:
        return self.a * torch.tanh(self.q)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        c = z @ self.Uc
        return l2n(z + (c * self.delta()) @ self.Uc.T)

    def n_params(self) -> int:
        return int(self.q.numel())


class LearnableSpectralMapping(SpectralMapping):
    """D3: Uc = QR(U0 + B A^T), with a fixed random A and learnable B.

    The perturbation is deliberately *not* bilinear in two trainable factors:
    with B = C = 0 the gradient of a bilinear form is exactly zero, so the
    subspace would never move.  Fixing A and training B keeps the gradient
    non-zero from the first step while preserving the low-rank structure and
    the QR orthonormalisation.
    """

    def __init__(self, U0: np.ndarray, a: float = 0.8, rank: int = 8,
                 anchor_weight: float = 1.0, seed: int = 0):
        super().__init__(U0, a)
        U0 = np.asarray(U0, dtype=np.float32)
        self.register_buffer("U0", torch.tensor(U0))
        d, k = U0.shape
        r = int(min(rank, d, k))
        g = torch.Generator().manual_seed(int(seed))
        A = torch.randn(k, r, generator=g) / float(np.sqrt(k))
        self.register_buffer("A", A)
        self.B = nn.Parameter(torch.zeros(d, r))
        self.anchor_weight = float(anchor_weight)

    def basis(self) -> torch.Tensor:
        U = self.U0 + self.B @ self.A.T
        Q, R = torch.linalg.qr(U)
        sign = torch.sign(torch.diagonal(R))
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
        return Q * sign

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        U = self.basis()
        c = z @ U
        return l2n(z + (c * self.delta()) @ U.T)

    def anchor_loss(self) -> torch.Tensor:
        return self.anchor_weight * ((self.basis() - self.U0) ** 2).sum()


class FusionMapping(nn.Module):
    """D4: shared common/specific re-weighting with two non-negative scalars."""

    def __init__(self, Uc: np.ndarray, gamma0: float = 1.0, beta0: float = 1.0,
                 bounds=(0.05, 20.0)):
        super().__init__()
        self.register_buffer("Uc", torch.tensor(np.asarray(Uc, dtype=np.float32)))
        self.raw_gamma = nn.Parameter(torch.tensor(_softplus_inv(gamma0)))
        self.raw_beta = nn.Parameter(torch.tensor(_softplus_inv(beta0)))
        self.lo, self.hi = float(bounds[0]), float(bounds[1])

    def weights(self):
        g = F.softplus(self.raw_gamma).clamp(self.lo, self.hi)
        b = F.softplus(self.raw_beta).clamp(self.lo, self.hi)
        return g, b

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        g, b = self.weights()
        c = (z @ self.Uc) @ self.Uc.T
        u = z - c
        return l2n(g * c + b * u)

    def n_params(self) -> int:
        return 2
