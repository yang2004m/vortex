"""Image-side local adapter: residual low-rank projection with learnable scale.

    g_I(z) = L2( z + gamma * W2 * GELU(W1 z) )

`gamma` starts small (0.1) so that the adapted embedding starts close to the
frozen one; this is the "preserve the pretrained space" requirement.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def l2n(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-9)


class ImageAdapter(nn.Module):
    def __init__(self, dim: int = 2048, hidden: int = 256, dropout: float = 0.1,
                 gamma_init: float = 0.1, learnable_gamma: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)), requires_grad=learnable_gamma)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.norm(self.fc1(z))))
        return l2n(z + self.gamma * self.fc2(h))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
