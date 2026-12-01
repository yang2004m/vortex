"""Optional XYWH box refinement head (Phase 6).

The head always receives the same input width: frozen visual embedding (d),
candidate geometry (4), and a text-difference block (d).  For the pure-visual
control the text block is zero, so B1/B2/B3/B4 have **identical parameter
counts** and the comparison is not confounded by capacity.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def decode_boxes(boxes: torch.Tensor, deltas: torch.Tensor,
                 image_size: float = 440.0, min_size: float = 16.0,
                 max_scale: float = 2.0) -> torch.Tensor:
    """boxes: (n,4) xyxy; deltas: (n,4) in xywh parameterisation."""
    x0, y0, x1, y1 = boxes.unbind(-1)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (x1 - x0).clamp_min(1e-3), (y1 - y0).clamp_min(1e-3)
    dx, dy, dw, dh = deltas.unbind(-1)
    cx = cx + w * dx
    cy = cy + h * dy
    w = (w * torch.exp(dw.clamp(-1.5, 1.5))).clamp_min(min_size)
    h = (h * torch.exp(dh.clamp(-1.5, 1.5))).clamp_min(min_size)
    w = w.clamp_max(image_size * max_scale)
    h = h.clamp_max(image_size * max_scale)
    nx0 = (cx - w / 2).clamp(0, image_size)
    ny0 = (cy - h / 2).clamp(0, image_size)
    nx1 = (cx + w / 2).clamp(0, image_size)
    ny1 = (cy + h / 2).clamp(0, image_size)
    return torch.stack([nx0, ny0, nx1, ny1], dim=-1)


class BoxRefiner(nn.Module):
    def __init__(self, dim: int = 2048, hidden: int = 128, dropout: float = 0.1,
                 image_size: float = 440.0):
        super().__init__()
        self.dim = dim
        self.image_size = float(image_size)
        self.net = nn.Sequential(
            nn.Linear(2 * dim + 4, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, v: torch.Tensor, boxes: torch.Tensor,
                text_block: torch.Tensor) -> torch.Tensor:
        geom = boxes / self.image_size
        x = torch.cat([v, geom, text_block], dim=-1)
        return decode_boxes(boxes, self.net(x), self.image_size)

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))
