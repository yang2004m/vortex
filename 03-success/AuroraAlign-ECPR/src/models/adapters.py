"""Selective Local Vision-Language Adapter (SLVA) components.

The frozen Qwen3-VL-Embedding-2B vectors are the only inputs; nothing here
touches the 2B backbone.  Adapters are residual low-rank projections with a
learnable scale ``gamma`` initialised small, so the adapted vector starts next
to the frozen one (representation preservation by construction).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def l2n(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-9)


class _ResidualAdapter(nn.Module):
    def __init__(self, dim: int = 2048, hidden: int = 256, dropout: float = 0.1,
                 gamma_init: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.norm(self.fc1(z))))
        return l2n(z + self.gamma * self.fc2(h))

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))


class ImageAdapter(_ResidualAdapter):
    pass


class TextAdapter(_ResidualAdapter):
    pass


class SLVA(nn.Module):
    """Image side + optional text side of the selective adapter."""

    def __init__(self, dim: int = 2048, hidden: int = 256, dropout: float = 0.1,
                 gamma_init: float = 0.1, image_side: bool = True,
                 text_side: bool = False):
        super().__init__()
        self.image_side = bool(image_side)
        self.text_side = bool(text_side)
        self.image = ImageAdapter(dim, hidden, dropout, gamma_init) if self.image_side else None
        self.text = TextAdapter(dim, hidden, dropout, gamma_init) if self.text_side else None

    def project_image(self, z: torch.Tensor) -> torch.Tensor:
        return self.image(z) if self.image is not None else l2n(z)

    def project_text(self, t: torch.Tensor) -> torch.Tensor:
        return self.text(t) if self.text is not None else l2n(t)

    def n_params(self) -> Dict[str, int]:
        out = {"image_adapter": self.image.n_params() if self.image is not None else 0,
               "text_adapter": self.text.n_params() if self.text is not None else 0}
        out["total"] = out["image_adapter"] + out["text_adapter"]
        return out


class ClassPrototypeModel(nn.Module):
    """Non-language baseline (A8): two learnable class prototypes on the image side."""

    def __init__(self, dim: int = 2048, hidden: int = 256, dropout: float = 0.1,
                 gamma_init: float = 0.1, init_pos: Optional[torch.Tensor] = None,
                 init_neg: Optional[torch.Tensor] = None):
        super().__init__()
        self.image = ImageAdapter(dim, hidden, dropout, gamma_init)
        self.pos = nn.Parameter(l2n(init_pos) if init_pos is not None
                                else l2n(torch.randn(dim)))
        self.neg = nn.Parameter(l2n(init_neg) if init_neg is not None
                                else l2n(torch.randn(dim)))

    def forward(self, z: torch.Tensor):
        h = self.image(z)
        return h, l2n(self.pos), l2n(self.neg)

    def n_params(self) -> Dict[str, int]:
        return {"image_adapter": self.image.n_params(), "class_prototypes": 2 * self.pos.numel()}


def build_model(kind: str, dim: int = 2048, hidden: int = 256, dropout: float = 0.1,
                gamma_init: float = 0.1, init_pos=None, init_neg=None):
    if kind == "image":
        return SLVA(dim, hidden, dropout, gamma_init, image_side=True, text_side=False)
    if kind == "dual":
        return SLVA(dim, hidden, dropout, gamma_init, image_side=True, text_side=True)
    if kind == "prototype":
        return ClassPrototypeModel(dim, hidden, dropout, gamma_init, init_pos, init_neg)
    raise ValueError(kind)


