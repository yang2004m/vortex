"""Image-side mapping wrappers (kept for the structure required by the task)."""
from __future__ import annotations

import torch

from subspace.spectral_mapping import SpectralMapping, l2n


class ImageMapping(torch.nn.Module):
    """Apply the shared spectral mapping to image vectors."""

    def __init__(self, Uc, a: float = 0.8):
        super().__init__()
        self.spectral = SpectralMapping(Uc, a=a)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.spectral(z)
