"""Intra-class relation distillation (TSRP method B).

Only same-class pairs are constrained, so that the model may still increase the
cross-class separation.  This is the variant that targets *within-class*
compression, which Phase 0 showed to be the dominant failure mode
(pos-pos cosine 0.817 -> 0.997).
"""
from __future__ import annotations

import torch

from .global_relation import global_relation_loss


def intra_relation_loss(S1: torch.Tensor, S0: torch.Tensor, n_pos: int) -> torch.Tensor:
    return global_relation_loss(S1, S0, n_pos=n_pos, mode="intra")
