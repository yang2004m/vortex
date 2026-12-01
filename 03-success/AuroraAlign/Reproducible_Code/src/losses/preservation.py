"""Representation-preservation loss (small-sample regularisation).

    L_preserve = mean_i || z_i' - z_i ||^2      (both L2-normalised)

This keeps the adapted embedding close to the frozen one, which limits
over-fitting when only ~90 training images are available.  It is ablated
(A5 vs A4) because it can also suppress useful adaptation.
"""
from __future__ import annotations

import torch


def preservation_loss(z_adapted: torch.Tensor, z_frozen: torch.Tensor) -> torch.Tensor:
    return ((z_adapted - z_frozen) ** 2).sum(dim=-1).mean()
