"""Cross-modal contrastive / prototype classification loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def align_loss(s_pos: torch.Tensor, s_neg: torch.Tensor, labels: torch.Tensor,
               weights: torch.Tensor | None = None) -> torch.Tensor:
    """Weighted cross-entropy over the two class scores (column 0 = negative)."""
    logits = torch.stack([s_neg, s_pos], dim=1)
    loss = F.cross_entropy(logits, labels.long(), reduction="none")
    if weights is None:
        return loss.mean()
    w = weights.clamp_min(0.0)
    return (loss * w).sum() / w.sum().clamp_min(1e-6)
