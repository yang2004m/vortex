"""Learnable / random class prototypes (T4 random fixed, T5 learnable).

Both are drop-in replacements for the text bank in the alignment loss:
    positives: K vectors, negatives: K vectors
Only T5 has parameters; T4 is generated once with a fixed seed and frozen.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class LearnablePrototypes(nn.Module):
    """K learnable unit prototypes per class (T5)."""

    def __init__(self, dim: int = 2048, k: int = 12, seed: int = 0, init: Optional[torch.Tensor] = None):
        super().__init__()
        if init is not None:
            base = init.clone().detach()
        else:
            g = torch.Generator().manual_seed(seed)
            base = torch.randn(2, k, dim, generator=g)
        self.prototypes = nn.Parameter(base)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.prototypes / self.prototypes.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        return p[0], p[1]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def random_prototypes(dim: int = 2048, k: int = 12, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Fixed non-semantic class codes (T4): unit vectors, one draw per seed."""
    rng = np.random.default_rng(seed)
    pos = rng.normal(size=(k, dim)).astype(np.float32)
    neg = rng.normal(size=(k, dim)).astype(np.float32)
    pos /= np.maximum(np.linalg.norm(pos, axis=1, keepdims=True), 1e-9)
    neg /= np.maximum(np.linalg.norm(neg, axis=1, keepdims=True), 1e-9)
    return pos, neg
