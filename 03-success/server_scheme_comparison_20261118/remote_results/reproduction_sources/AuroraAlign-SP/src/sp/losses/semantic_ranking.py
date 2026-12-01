"""Semantic ranking constraint (TSRP method D).

Requires, for every text i, that the adapted similarity to a *semantically
related* text be larger than to a *morphologically opposite* text by a margin:

    s(hat t_i, hat t_j+) >= s(hat t_i, hat t_k-) + m

Relation labels come from an explicit, auditable rule set over the actual
description wording (`src/sp/relation_graph.py`), never from the model.  Texts
whose wording does not clearly place them are marked `unknown` and skipped.
"""
from __future__ import annotations

import torch


def ranking_loss(S1: torch.Tensor, groups: torch.Tensor, unknown: torch.Tensor,
                 margin: float = 0.1) -> torch.Tensor:
    """groups: (n,) int labels; pairs are same-group (positive) vs different-group (negative)."""
    n = len(S1)
    same = (groups.view(-1, 1) == groups.view(1, -1))
    valid = ~unknown.view(-1, 1) & ~unknown.view(1, -1)
    eye = torch.eye(n, dtype=torch.bool, device=S1.device)
    pos = same & valid & ~eye
    neg = (~same) & valid & ~eye
    if pos.sum() == 0 or neg.sum() == 0:
        return torch.zeros((), device=S1.device)
    a = S1[pos].view(-1, 1)
    b = S1[neg].view(1, -1)
    return torch.relu(margin - a + b).mean()
