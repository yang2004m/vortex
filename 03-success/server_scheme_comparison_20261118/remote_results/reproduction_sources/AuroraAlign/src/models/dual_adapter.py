"""Dual adapter: composes the image-side and (optional) text-side projections.

The class score is a smooth maximum over the positive / negative code bank:

    s+(z) = logsumexp_j <z', t'_j> / tau ,   s-(z) = logsumexp_j <z', t'_j> / tau

Using logsumexp (instead of a single mean prototype) means a region may match
*several* morphology descriptions (Spiral AND Curl), which is the correct
semantics for auroral shapes and avoids treating all non-corresponding texts as
hard negatives.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .image_adapter import ImageAdapter, l2n
from .text_adapter import TextAdapter


class DualAdapter(nn.Module):
    def __init__(self, dim: int = 2048, hidden: int = 256, dropout: float = 0.1,
                 dual_side: bool = True, gamma_init: float = 0.1,
                 temperature: float = 0.07, learnable_temperature: bool = True,
                 image_side: bool | None = None, text_side: bool | None = None):
        super().__init__()
        # `dual_side` is kept for backward compatibility; explicit flags win.
        if image_side is None:
            image_side = True
        if text_side is None:
            text_side = bool(dual_side)
        self.image_side = bool(image_side)
        self.text_side = bool(text_side)
        self.image = ImageAdapter(dim, hidden, dropout, gamma_init) if self.image_side else None
        self.text = TextAdapter(dim, hidden, dropout, gamma_init) if self.text_side else None
        self.dual_side = self.image_side and self.text_side
        self.logit_scale = nn.Parameter(torch.tensor(float(-torch.log(torch.tensor(temperature))))) \
            if learnable_temperature else None

    def temperature(self) -> torch.Tensor:
        if self.logit_scale is not None:
            return self.logit_scale.exp().clamp(max=100.0)
        return torch.tensor(1.0 / 0.07)

    def project_image(self, z: torch.Tensor) -> torch.Tensor:
        return self.image(z) if self.image is not None else l2n(z)

    def project_text(self, t: torch.Tensor) -> torch.Tensor:
        return self.text(t) if self.text is not None else l2n(t)

    def class_scores(self, h: torch.Tensor, t_pos: torch.Tensor, t_neg: torch.Tensor):
        tau = self.temperature()
        tp = self.project_text(t_pos)
        tn = self.project_text(t_neg)
        return (torch.logsumexp((h @ tp.t()) / tau, dim=1),
                torch.logsumexp((h @ tn.t()) / tau, dim=1))

    def forward(self, z: torch.Tensor, t_pos: torch.Tensor, t_neg: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.project_image(z)
        s_pos, s_neg = self.class_scores(h, t_pos, t_neg)
        return {"h": h, "s_pos": s_pos, "s_neg": s_neg, "score": s_pos - s_neg}

    def n_params(self) -> Dict[str, int]:
        out = {"image_adapter": self.image.n_params() if self.image is not None else 0}
        if self.text is not None:
            out["text_adapter"] = self.text.n_params()
        if self.logit_scale is not None:
            out["temperature"] = 1
        out["total"] = sum(out.values())
        return out

