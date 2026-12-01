"""Neighbourhood relation distillation (TSRP method C).

For every text we take its Top-K nearest neighbours **in the frozen relation
matrix S0** (so the neighbourhood is defined by the original science text, not by
the model being trained) and require the adapted similarity ordering over that
neighbourhood to stay close to the original.

Two forms are provided:
    mse : squared difference of the raw similarities over the neighbourhood
    kl  : KL between softmax(S0/tau) and softmax(S1/tau) restricted to the neighbourhood
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def neighbourhood_mask(S0: torch.Tensor, k: int = 4) -> torch.Tensor:
    n = len(S0)
    m = torch.zeros_like(S0, dtype=torch.bool)
    for i in range(n):
        # exclude self by setting the diagonal to -inf for the top-k search
        row = S0[i].clone()
        row[i] = -1e4
        idx = torch.topk(row, min(k, n - 1)).indices
        m[i, idx] = True
    return m


def neighbourhood_relation_loss(S1: torch.Tensor, S0: torch.Tensor, k: int = 4,
                                form: str = "mse", tau: float = 0.1) -> torch.Tensor:
    m = neighbourhood_mask(S0.detach(), k)
    if form == "mse":
        return ((S1 - S0)[m] ** 2).mean()
    p = F.log_softmax(S0.detach() / tau, dim=-1)
    q = F.log_softmax(S1 / tau, dim=-1)
    return F.kl_div(q[m], p[m], log_target=True, reduction="batchmean")
