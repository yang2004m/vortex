"""Geometry-Regularised Local Cross-Modal Adapter (v2).

Frozen Qwen3-VL-Embedding stays untouched; only the following are trained:

    ResidualProjector (image side)   d -> hidden -> d  with a residual path
    ResidualProjector (text side)    same, applied to the text bank (dual side)
    learnable log-temperature
    optional geometry head (linear probe on the adapted image embedding)

Losses
------
L_cls   prototype / contrastive cross-modal classification (image region vs text bank)
L_hard  extra weight on reliable hard negatives (Phase 4)
L_con   consistency between morphology-preserving views of the same region (Phase 5)
L_geo   geometry regulariser on the winding coherence, weighted by q_g (Phase 6)

    L = L_cls(+L_hard) + w_c L_con + w_g L_geo

Nothing here uses a ground-truth box at inference; the adapter only re-scores
candidate regions.  Trainable parameters are counted in `param_report()`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def l2n(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-9)


class ResidualProjector(nn.Module):
    def __init__(self, d_in: int = 2048, d_hidden: int = 256, dropout: float = 0.1, residual: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_in)
        self.norm = nn.LayerNorm(d_hidden)
        self.drop = nn.Dropout(dropout)
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.norm(self.fc1(x))))
        delta = self.fc2(h)
        out = x + delta if self.residual else delta
        return l2n(out)


@dataclass
class AdapterConfig:
    d_in: int = 2048
    hidden: int = 256
    dropout: float = 0.1
    residual: bool = True
    dual_side: bool = True
    learnable_temperature: bool = True
    temperature: float = 0.07
    loss_type: str = "contrastive"     # 'contrastive' (logsumexp over texts) or 'prototype'
    use_geometry: bool = False
    use_consistency: bool = False


class CrossModalAdapter(nn.Module):
    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        self.cfg = cfg
        self.image_proj = ResidualProjector(cfg.d_in, cfg.hidden, cfg.dropout, cfg.residual)
        self.text_proj = ResidualProjector(cfg.d_in, cfg.hidden, cfg.dropout, cfg.residual) if cfg.dual_side else None
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(1.0 / cfg.temperature)))) if cfg.learnable_temperature \
            else None
        self.geo_head = nn.Linear(cfg.d_in, 1) if cfg.use_geometry else None

    # ----- projections -----
    def project_image(self, z: torch.Tensor) -> torch.Tensor:
        return self.image_proj(z)

    def project_text(self, t: torch.Tensor) -> torch.Tensor:
        if self.text_proj is not None:
            return self.text_proj(t)
        return l2n(t)

    def temperature(self) -> torch.Tensor:
        if self.logit_scale is not None:
            return self.logit_scale.exp().clamp(max=100.0)
        return torch.tensor(1.0 / self.cfg.temperature)

    # ----- scores -----
    def class_scores(self, h: torch.Tensor, t_pos: torch.Tensor, t_neg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(s_pos, s_neg) per region: smooth-max over the positives / negatives bank."""
        tau = self.temperature()
        sp = (h @ t_pos.t()) / tau
        sn = (h @ t_neg.t()) / tau
        if self.cfg.loss_type == "prototype":
            cp = l2n(t_pos.mean(0, keepdim=True))
            cn = l2n(t_neg.mean(0, keepdim=True))
            return (h @ cp.t()).squeeze(-1), (h @ cn.t()).squeeze(-1)
        return torch.logsumexp(sp, dim=1), torch.logsumexp(sn, dim=1)

    def forward(self, z: torch.Tensor, t_pos: torch.Tensor, t_neg: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.project_image(z)
        tp = self.project_text(t_pos)
        tn = self.project_text(t_neg)
        s_pos, s_neg = self.class_scores(h, tp, tn)
        out = {"h": h, "s_pos": s_pos, "s_neg": s_neg, "tp": tp, "tn": tn}
        if self.geo_head is not None:
            out["geo_pred"] = self.geo_head(h).squeeze(-1)
        return out

    # ----- losses -----
    def classification_loss(self, s_pos: torch.Tensor, s_neg: torch.Tensor,
                            labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        logits = torch.stack([s_neg, s_pos], dim=1)     # column 0 = negative class, 1 = positive
        return (F.cross_entropy(logits, labels.long(), reduction="none") * weights).sum() / weights.sum().clamp_min(1e-6)

    def consistency_loss(self, h_a: torch.Tensor, h_v: torch.Tensor,
                         logits_a: torch.Tensor, logits_v: torch.Tensor) -> torch.Tensor:
        l_emb = (1.0 - (h_a * h_v).sum(dim=-1)).mean()
        p_a = F.log_softmax(logits_a, dim=-1)
        p_v = F.log_softmax(logits_v, dim=-1)
        l_dist = F.kl_div(p_a, p_v.exp(), reduction="batchmean")
        return 0.5 * (l_emb + l_dist)

    def geometry_loss(self, geo_pred: torch.Tensor, geo_target: torch.Tensor,
                      weights: torch.Tensor, h_pos: torch.Tensor, s_pos_pos: torch.Tensor,
                      margin: float = 0.15) -> torch.Tensor:
        """Weighted regression + pairwise ranking among positives with different winding."""
        w = weights.clamp_min(0.0)
        reg = (((geo_pred - geo_target) ** 2) * w).sum() / w.sum().clamp_min(1e-6)
        # ranking: pairs of positives where the winding target differs enough
        n = geo_target.shape[0]
        if n < 2:
            return reg
        gt = geo_target.unsqueeze(1) - geo_target.unsqueeze(0)          # (i,j)
        sp = s_pos_pos.unsqueeze(1) - s_pos_pos.unsqueeze(0)
        mask = (gt.abs() >= margin) & (w.unsqueeze(1) > 0) & (w.unsqueeze(0) > 0)
        if mask.sum() == 0:
            return reg
        rank = torch.relu(margin - torch.sign(gt) * sp)[mask]
        return reg + rank.mean()


def param_report(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    parts = {name: sum(p.numel() for p in mod.parameters() if p.requires_grad)
             for name, mod in model.named_children()}
    return {"total_trainable": int(total), **{k: int(v) for k, v in parts.items()}}
