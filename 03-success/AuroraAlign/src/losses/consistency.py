"""Cross-scale / multi-view consistency loss (Phase 4).

    L_cons = || p(P) - p(P') ||^2      with p = softmax([s-, s+])

Views with a different *containment* of the target should not be forced to agree
(a partial target legitimately has lower confidence), so pairs are weighted by a
containment factor supplied by the caller (1.0 for same-scale/context views that
still contain the target, lower otherwise).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def consistency_loss(logits_a: torch.Tensor, logits_v: torch.Tensor,
                     weights: torch.Tensor | None = None) -> torch.Tensor:
    p = F.log_softmax(logits_a, dim=-1)
    q = F.softmax(logits_v, dim=-1)
    per = (p.exp() - q).pow(2).sum(dim=-1)
    if weights is None:
        return per.mean()
    w = weights.clamp_min(0.0)
    return (per * w).sum() / w.sum().clamp_min(1e-6)
