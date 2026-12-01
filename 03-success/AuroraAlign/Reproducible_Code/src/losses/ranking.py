"""Margin ranking loss for cross-modal hard-negative discrimination (Phase 3).

    L_hard = max(0, m - s(P+, T+) + s(P-, T+))

For each positive region we pair it with the mined hard negatives of the same
mini-batch and require the positive to score higher by at least `margin`.
"""
from __future__ import annotations

import torch


def margin_ranking_loss(s_pos_pos: torch.Tensor, s_neg_pos: torch.Tensor, margin: float = 0.1) -> torch.Tensor:
    """s_pos_pos: s(P+, T+) for positives; s_neg_pos: s(P-, T+) for hard negatives."""
    if s_pos_pos.numel() == 0 or s_neg_pos.numel() == 0:
        return torch.zeros((), device=s_pos_pos.device, dtype=torch.float32)
    a = s_pos_pos.view(-1, 1)
    b = s_neg_pos.view(1, -1)
    return torch.relu(margin - a + b).mean()


def hard_sample_weights(is_hard: torch.Tensor, weight: float = 2.0) -> torch.Tensor:
    return torch.where(is_hard.bool(), torch.full_like(is_hard.float(), float(weight)),
                       torch.ones_like(is_hard.float()))
