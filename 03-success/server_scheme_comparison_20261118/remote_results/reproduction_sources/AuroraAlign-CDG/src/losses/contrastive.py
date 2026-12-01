"""Contrastive / alignment losses for the differential branch."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def multi_positive_infonce(sim: torch.Tensor, pos_mask: torch.Tensor,
                           tau: float = 0.07) -> torch.Tensor:
    """Masked InfoNCE over one row per region: positives marked in pos_mask."""
    z = sim / tau
    log_den = torch.logsumexp(z, dim=1)
    pos = z.masked_fill(~pos_mask, torch.finfo(z.dtype).min / 4)
    log_num = torch.logsumexp(pos, dim=1)
    valid = pos_mask.any(dim=1)
    if valid.sum() == 0:
        return sim.sum() * 0.0
    return (log_den - log_num)[valid].mean()


def cosine_align(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(a, b, dim=-1).mean()
