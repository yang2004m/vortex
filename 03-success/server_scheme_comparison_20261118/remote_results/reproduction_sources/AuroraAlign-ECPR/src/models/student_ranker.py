"""Lightweight evidence-conditioned student ranker (code only; not trained)."""
from __future__ import annotations

import torch
import torch.nn as nn


class StudentRanker(nn.Module):
    def __init__(self, dim: int = 2048, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 6, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, 1))

    def forward(self, emb, feats):
        return self.net(torch.cat([emb, feats], dim=-1)).squeeze(-1)


def pairwise_loss(s_i, s_j, y, w=None):
    """y=1 if i preferred, 0 if j, 0.5 tie; weighted logistic."""
    logit = s_i - s_j
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")
    if w is not None:
        loss = loss * w
    return loss.mean()
