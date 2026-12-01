"""CSDM: common–specific disentangled mapping for frozen vision-language features.

Variants (task table 9.2)
    D2  fixed common subspace Uc + learnable spectral weights (k params)
    D3  learnable common subspace (low-rank perturbation, QR) + spectral weights
    D4  common/specific fusion with two learnable non-negative scalars
    D5  D2 + image-side low-rank residual adapter
    D6  D2 + image- and text-side low-rank residual adapters
    D7  ordinary image adapter with the same parameter budget as D5/D6
    D7s rank-1 map with a budget comparable to D2 (k <= 64 params)

The shared mapping W acts on both modalities; only D5/D6 add modality-specific
residuals.  Every output is L2-normalised so cosine scores remain comparable
with the frozen baseline.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from subspace.spectral_mapping import (FusionMapping, LearnableSpectralMapping,
                                       SpectralMapping, l2n)


class ResidualAdapter(nn.Module):
    """Low-rank residual adapter, zero-initialised output (gamma small)."""

    def __init__(self, dim: int, hidden: int = 256, dropout: float = 0.1,
                 gamma_init: float = 0.1, zero_init: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        if zero_init:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.norm(self.fc1(z))))
        return l2n(z + self.gamma * self.fc2(h))

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


class RankOneMap(nn.Module):
    """I + v u^T with v zero-initialised (2d + 1 parameters)."""

    def __init__(self, dim: int):
        super().__init__()
        self.u = nn.Parameter(torch.randn(dim) / np.sqrt(dim))
        self.v = nn.Parameter(torch.zeros(dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return l2n(z + torch.outer(z @ self.u, self.v))

    def n_params(self) -> int:
        return int(self.u.numel() + self.v.numel())


class CSDM(nn.Module):
    def __init__(self, variant: str, Uc: np.ndarray, dim: int = 2048,
                 hidden: int = 256, dropout: float = 0.1, a: float = 0.8,
                 learnable_rank: int = 8, anchor_weight: float = 1.0,
                 fusion_init=(1.0, 1.0), fusion_bounds=(0.05, 20.0),
                 zero_init: bool = True):
        super().__init__()
        self.variant = str(variant)
        self.dim = int(dim)
        self.Uc = np.asarray(Uc)
        self.spectral = None
        self.fusion = None
        self.image_res = None
        self.text_res = None
        self.image_adapter = None
        self.rank1 = None

        if self.variant in ("D2", "D5", "D6"):
            self.spectral = SpectralMapping(Uc, a=a)
        elif self.variant in ("D2I", "D2T"):
            # single-modality ablations: the same spectral map on one side only
            self.spectral = SpectralMapping(Uc, a=a)
        elif self.variant == "D3":
            self.spectral = LearnableSpectralMapping(Uc, a=a, rank=learnable_rank,
                                                     anchor_weight=anchor_weight)
        elif self.variant == "D4":
            self.fusion = FusionMapping(Uc, fusion_init[0], fusion_init[1], fusion_bounds)
        elif self.variant == "D7":
            self.image_adapter = ResidualAdapter(dim, hidden, dropout, zero_init=zero_init)
        elif self.variant == "D7s":
            self.rank1 = RankOneMap(dim)
        else:
            raise ValueError(self.variant)

        if self.variant in ("D5", "D6"):
            self.image_res = ResidualAdapter(dim, hidden, dropout, zero_init=zero_init)
        if self.variant == "D6":
            self.text_res = ResidualAdapter(dim, hidden, dropout, zero_init=zero_init)

    # ---- mapping ------------------------------------------------------
    def _shared(self, x: torch.Tensor) -> torch.Tensor:
        if self.fusion is not None:
            return self.fusion(x)
        if self.spectral is not None:
            return self.spectral(x)
        return x

    def project_image(self, z: torch.Tensor) -> torch.Tensor:
        if self.variant == "D7":
            return self.image_adapter(z)
        if self.variant == "D7s":
            return self.rank1(z)
        if self.variant == "D2T":
            return l2n(z)
        z = self._shared(z)
        if self.image_res is not None:
            z = self.image_res(z)
        return l2n(z)

    def project_text(self, t: torch.Tensor) -> torch.Tensor:
        if self.variant in ("D7", "D7s", "D2I"):
            return l2n(t)
        t = self._shared(t)
        if self.text_res is not None:
            t = self.text_res(t)
        return l2n(t)

    # ---- regularisation ----------------------------------------------
    def regularization(self) -> torch.Tensor:
        reg = torch.zeros((), device=self._device())
        if isinstance(self.spectral, SpectralMapping):
            reg = reg + (self.spectral.q ** 2).mean()
        if isinstance(self.spectral, LearnableSpectralMapping):
            reg = reg + self.spectral.anchor_loss()
        if self.fusion is not None:
            g, b = self.fusion.weights()
            reg = reg + (g - 1.0) ** 2 + (b - 1.0) ** 2
        return reg

    def _device(self):
        for p in self.parameters():
            return p.device
        return torch.device("cpu")

    def map_diagnostics(self) -> Dict[str, float]:
        out = {}
        if self.spectral is not None:
            with torch.no_grad():
                d = self.spectral.delta().detach().cpu().numpy()
            out["spectral_delta_abs_mean"] = float(np.abs(d).mean())
            out["spectral_delta_max"] = float(np.abs(d).max())
        if self.fusion is not None:
            with torch.no_grad():
                g, b = self.fusion.weights()
            out["fusion_gamma"] = float(g)
            out["fusion_beta"] = float(b)
        return out

    def n_params(self) -> Dict[str, int]:
        parts = {name: int(sum(p.numel() for p in m.parameters()))
                 for name, m in [("spectral", self.spectral), ("fusion", self.fusion),
                                 ("image_residual", self.image_res),
                                 ("text_residual", self.text_res),
                                 ("image_adapter", self.image_adapter),
                                 ("rank1", self.rank1)] if m is not None}
        parts["total"] = int(sum(parts.values()))
        return parts
