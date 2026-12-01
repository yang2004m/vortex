"""Text-side mapping wrappers (kept for the structure required by the task)."""
from __future__ import annotations

import torch

from subspace.spectral_mapping import FusionMapping, SpectralMapping, l2n


class TextMapping(torch.nn.Module):
    """Apply the shared mapping to text vectors (optionally with a residual)."""

    def __init__(self, Uc, a: float = 0.8, kind: str = "spectral"):
        super().__init__()
        self.kind = kind
        self.map = FusionMapping(Uc) if kind == "fusion" else SpectralMapping(Uc, a=a)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return l2n(self.map(t))
