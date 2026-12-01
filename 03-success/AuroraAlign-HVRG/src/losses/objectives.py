"""Losses: region-level supervision, selective multi-positive alignment, preservation."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def region_ce(s_pos: torch.Tensor, s_neg: torch.Tensor,
              y: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Cross-entropy over the two class scores (column 0 = negative)."""
    logits = torch.stack([s_neg, s_pos], dim=1)
    loss = F.cross_entropy(logits, y.long(), reduction="none")
    if weights is None:
        return loss.mean()
    w = weights.clamp_min(0.0)
    return (loss * w).sum() / w.sum().clamp_min(1e-6)


def selective_multipos(sim: torch.Tensor, pos_idx: torch.Tensor, pos_w: torch.Tensor,
                       neg_idx: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """Multi-positive InfoNCE restricted to the region's own candidate set.

    sim       : (B, T) cosine similarities to the union text set
    pos_idx   : (B, K) column indices of the region's positive texts, -1 = pad
    pos_w     : (B, K) non-negative weights (Match 1.0, Partial 0.25, ...)
    neg_idx   : (T,) boolean mask of category-level negative columns
    tau       : temperature

    L_i = -log( sum_{j in T+} w_j exp(s_ij/tau) /
                ( sum_{j in T+} w_j exp(s_ij/tau) + sum_{k in T-} exp(s_ik/tau) ) )

    Regions with no positive pair contribute nothing (masked out); every region's
    loss is already a normalised probability, so a region with more positive
    texts does not automatically get a larger gradient.  Weights are renormalised
    per region to mean 1 so that P3's 1.0/0.25 scheme is comparable to P1.
    """
    z = sim / tau
    mask = pos_idx >= 0
    idx = pos_idx.clamp_min(0)
    s_pos = torch.gather(z, 1, idx)
    w = pos_w.clamp_min(0.0)
    # per-region weight normalisation (mean weight = 1 over the true positives)
    n = mask.sum(dim=1, keepdim=True).clamp_min(1)
    w = w / (w.masked_fill(~mask, 0.0).sum(dim=1, keepdim=True) / n).clamp_min(1e-6)
    log_w = torch.log(w.clamp_min(1e-9))
    neg_inf = torch.finfo(z.dtype).min / 4
    log_num = torch.logsumexp((s_pos + log_w).masked_fill(~mask, neg_inf), dim=1)
    log_neg = torch.logsumexp(z[:, neg_idx], dim=1)
    log_den = torch.logaddexp(log_num, log_neg)
    per_region = log_den - log_num
    has = mask.any(dim=1)
    if has.sum() == 0:
        return sim.new_zeros(())
    return per_region[has].mean()


def preservation(h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Per-vector squared L2 distance to the frozen vector."""
    return ((h - z) ** 2).sum(dim=1).mean()


def logsumexp_class_score(sim: torch.Tensor, pos_idx: torch.Tensor,
                          neg_idx: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """Inference class score: logsumexp(pos/tau) - logsumexp(neg/tau) over the full banks."""
    z = sim / tau
    return (torch.logsumexp(z[:, pos_idx], dim=1) - torch.logsumexp(z[:, neg_idx], dim=1))


