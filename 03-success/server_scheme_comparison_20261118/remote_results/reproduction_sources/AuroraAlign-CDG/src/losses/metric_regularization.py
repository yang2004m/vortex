"""Regularisation of the low-rank metric."""
from __future__ import annotations

import torch


def spectral_penalty(a: torch.Tensor) -> torch.Tensor:
    return (a ** 2).sum()


def anchor_penalty(Q: torch.Tensor, Q0: torch.Tensor) -> torch.Tensor:
    return ((Q - Q0) ** 2).sum()


def orthonormality_error(Q: torch.Tensor) -> torch.Tensor:
    return ((Q.T @ Q - torch.eye(Q.shape[1], device=Q.device)) ** 2).sum()
