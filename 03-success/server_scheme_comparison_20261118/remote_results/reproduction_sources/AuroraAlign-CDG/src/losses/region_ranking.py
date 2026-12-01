"""Region-ranking loss from IoU-derived candidate pairs (training folds only)."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def pairwise_ranking_loss(scores: torch.Tensor, ious: torch.Tensor,
                          delta: float = 0.1, tau: float = 0.1,
                          ignore_iou: float = 0.1,
                          max_pairs: int = 4096) -> torch.Tensor:
    """log(1+exp(-(s_i - s_j)/tau)) for pairs with IoU_i > IoU_j + delta.

    Pairs in which both candidates are unlabeled (IoU < ignore_iou) are
    dropped: an unlabeled candidate is not automatically a hard negative.
    """
    s = scores.reshape(-1)
    q = ious.reshape(-1)
    n = s.numel()
    if n < 2:
        return s.sum() * 0.0
    i, j = torch.triu_indices(n, n, offset=1)
    qi, qj = q[i], q[j]
    valid = (torch.abs(qi - qj) > delta) & ~((qi < ignore_iou) & (qj < ignore_iou))
    if valid.sum() == 0:
        return s.sum() * 0.0
    i, j = i[valid], j[valid]
    if i.numel() > max_pairs:
        sel = torch.randperm(i.numel(), device=i.device)[:max_pairs]
        i, j = i[sel], j[sel]
    hi = torch.where(q[i] > q[j], i, j)
    lo = torch.where(q[i] > q[j], j, i)
    return F.softplus(-(s[hi] - s[lo]) / tau).mean()


def ignore_mask(ious: torch.Tensor, ignore_iou: float) -> torch.Tensor:
    return ious >= ignore_iou
