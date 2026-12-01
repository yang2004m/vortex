"""Text-side local adapter (same residual structure as the image side).

Training the text side is optional; Phase 2 compares image-only, text-only and
dual adaptation with identical budgets.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .image_adapter import l2n


class TextAdapter(nn.Module):
    def __init__(self, dim: int = 2048, hidden: int = 256, dropout: float = 0.1,
                 gamma_init: float = 0.1, learnable_gamma: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)), requires_grad=learnable_gamma)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.norm(self.fc1(t))))
        return l2n(t + self.gamma * self.fc2(h))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
