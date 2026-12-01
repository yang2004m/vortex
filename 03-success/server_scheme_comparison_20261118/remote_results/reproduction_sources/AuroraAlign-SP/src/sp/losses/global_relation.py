"""Global relation distillation (TSRP method A).

    L_rel = mean_{(i,j) in Omega} ( S1_ij - S0_ij )^2 ,  Omega = all valid pairs

Omega excludes the diagonal.  Pair count is balanced by construction (N(N-1)
pairs), but the *information* is unbalanced: most pairs are cross-class when the
two classes have equal size, so we report the intra/cross split alongside.
"""
from __future__ import annotations

import torch


def pair_mask(n: int, mode: str, n_pos: int | None = None, device=None) -> torch.Tensor:
    m = ~torch.eye(n, dtype=torch.bool, device=device)
    if mode == "intra" and n_pos is not None:
        intra = torch.zeros_like(m)
        intra[:n_pos, :n_pos] = ~torch.eye(n_pos, dtype=torch.bool, device=device)
        intra[n_pos:, n_pos:] = ~torch.eye(n - n_pos, dtype=torch.bool, device=device)
        return intra
    return m


def global_relation_loss(S1: torch.Tensor, S0: torch.Tensor, n_pos: int | None = None,
                         mode: str = "full") -> torch.Tensor:
    mask = pair_mask(len(S1), mode, n_pos, S1.device)
    return ((S1 - S0)[mask] ** 2).mean()
