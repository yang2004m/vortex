"""Matched-capacity, anchor-conditioned ideal-curve grouping probe.

No IDs, graph edges or targets enter the model.  The observed marked-terminal
membership is the sole graph classifier.  Pair identities enter training loss
only; this is privileged relational supervision, not image localisation.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GroupingTransformer(nn.Module):
    def __init__(self, config: dict | None = None):
        super().__init__()
        cfg = dict(input_dim=25, dim=64, heads=4, layers=3, dropout=0.0)
        if config:
            cfg.update(config)
        if cfg != dict(input_dim=25, dim=64, heads=4, layers=3, dropout=0.0):
            raise ValueError("This bounded probe fixes 25->64, 3 layers, 4 heads, dropout=0")
        self.token = nn.Sequential(nn.Linear(25, 64), nn.GELU(), nn.Linear(64, 64))
        layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=3, norm=nn.LayerNorm(64), enable_nested_tensor=False,
        )
        self.member_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != 2 or x.shape[-1] != 25:
            raise ValueError("x must be [families,2,nodes,25]")
        if valid.shape != x.shape[:-1] or valid.dtype != torch.bool:
            raise ValueError("valid must be a boolean mask matching x")
        marked = valid & (x[..., 24] > 0.5)
        if not bool(torch.all(marked.sum(-1) == 1)):
            raise ValueError("Each view requires exactly one observed marked terminal")
        b, views, n, _ = x.shape
        # Remove only the suffix invalid in every family/view.  Counting valid
        # nodes would incorrectly truncate valid tokens after a permutation.
        work_n = int(valid.any(dim=(0, 1)).nonzero(as_tuple=False)[-1, 0].item()) + 1
        work_x = x[:, :, :work_n, :]
        work_valid = valid[:, :, :work_n]
        flat_valid = work_valid.reshape(b * views, work_n)
        features = self.token(work_x.reshape(b * views, work_n, 25))
        encoded = self.encoder(features, src_key_padding_mask=~flat_valid)
        logits = self.member_head(encoded).squeeze(-1).reshape(b, views, work_n)
        logits = logits.masked_fill(~work_valid, 0.0)
        logits = F.pad(logits, (0, n - work_n), value=0.0)
        # No additional class head, pooling feature or global bypass.
        class_logits = (logits * marked.to(logits.dtype)).sum(-1)
        return {"member_logits": logits, "class_logits": class_logits}


def compute_losses(
    outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], arm: str,
    pair_weight: float = 0.25, pair_margin: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Equal family/view means; pair groups each get one half of pair weight.

    Only call this on the training split.  Training main IDs must be unique in
    each view and match across views (checked by the driver/preflight).  Evaluation
    deliberately does not use this loss, since split diagnostics duplicate IDs.
    """
    if arm not in ("A", "B", "C"):
        raise ValueError(arm)
    logits = outputs["member_logits"]
    target = batch["target"].to(logits.dtype)
    valid = batch["valid"]
    weights = batch["weight"].to(logits.dtype) * valid.to(logits.dtype)
    class_loss = F.binary_cross_entropy_with_logits(
        outputs["class_logits"], batch["cls"].to(logits.dtype),
    )
    member_loss = (
        (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weights).sum(-1)
        / weights.sum(-1).clamp_min(torch.finfo(logits.dtype).tiny)
    ).mean()
    zero = logits.sum() * 0.0
    changed_loss = stable_loss = pair_loss = zero
    if arm == "C":
        ids = batch["main_id"]
        matched = (
            (ids[:, 0, :, None] == ids[:, 1, None, :])
            & (ids[:, 0, :, None] >= 0)
            & valid[:, 0, :, None] & valid[:, 1, None, :]
        )
        delta_target = target[:, 1, None, :] - target[:, 0, :, None]
        delta_logit = logits[:, 1, None, :] - logits[:, 0, :, None]
        changed = matched & (delta_target.abs() > 0.5)
        stable = matched & (delta_target.abs() < 0.5)
        # A missing group is a malformed train family, not a zero-loss example.
        if not bool(torch.all(changed.sum((1, 2)) > 0) & torch.all(stable.sum((1, 2)) > 0)):
            raise ValueError("Each training family needs changed and stable main fragments")
        changed_each = (
            (F.softplus(pair_margin - delta_target.sign() * delta_logit) * changed).sum((1, 2))
            / changed.sum((1, 2))
        )
        stable_each = (
            (F.smooth_l1_loss(delta_logit, torch.zeros_like(delta_logit), reduction="none") * stable).sum((1, 2))
            / stable.sum((1, 2))
        )
        changed_loss, stable_loss = changed_each.mean(), stable_each.mean()
        pair_loss = (0.5 * (changed_each + stable_each)).mean()
    total = class_loss
    if arm in ("B", "C"):
        total = total + member_loss
    if arm == "C":
        total = total + pair_weight * pair_loss
    return {
        "total": total, "class": class_loss, "member": member_loss,
        "pair": pair_loss, "pair_changed": changed_loss, "pair_stable": stable_loss,
    }
