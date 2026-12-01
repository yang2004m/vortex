"""Box regression losses for the text-conditioned refiner (Phase 5)."""
from __future__ import annotations

import torch


def smooth_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.smooth_l1_loss(pred, target, reduction="mean")


def giou_loss(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    """1 - GIoU for (cx, cy, w, h) boxes in pixel units."""
    def to_xyxy(b):
        x1 = b[:, 0] - b[:, 2] / 2
        y1 = b[:, 1] - b[:, 3] / 2
        x2 = b[:, 0] + b[:, 2] / 2
        y2 = b[:, 1] + b[:, 3] / 2
        return torch.stack([x1, y1, x2, y2], dim=1)

    p = to_xyxy(pred_boxes)
    t = to_xyxy(target_boxes)
    ix1 = torch.max(p[:, 0], t[:, 0]); iy1 = torch.max(p[:, 1], t[:, 1])
    ix2 = torch.min(p[:, 2], t[:, 2]); iy2 = torch.min(p[:, 3], t[:, 3])
    inter = (ix2 - ix1).clamp_min(0) * (iy2 - iy1).clamp_min(0)
    ap = (p[:, 2] - p[:, 0]).clamp_min(0) * (p[:, 3] - p[:, 1]).clamp_min(0)
    at = (t[:, 2] - t[:, 0]).clamp_min(0) * (t[:, 3] - t[:, 1]).clamp_min(0)
    union = ap + at - inter
    iou = inter / union.clamp_min(1e-6)
    cx1 = torch.min(p[:, 0], t[:, 0]); cy1 = torch.min(p[:, 1], t[:, 1])
    cx2 = torch.max(p[:, 2], t[:, 2]); cy2 = torch.max(p[:, 3], t[:, 3])
    carea = (cx2 - cx1).clamp_min(0) * (cy2 - cy1).clamp_min(0)
    giou = iou - (carea - union) / carea.clamp_min(1e-6)
    return (1 - giou).mean()


def box_loss(pred: torch.Tensor, target: torch.Tensor, giou_weight: float = 1.0,
             weights: torch.Tensor | None = None) -> torch.Tensor:
    l1 = torch.nn.functional.smooth_l1_loss(pred, target, reduction="none").sum(dim=-1)
    g = giou_loss(pred, target)
    if weights is not None:
        w = weights.clamp_min(0.0)
        l1 = (l1 * w).sum() / w.sum().clamp_min(1e-6)
    else:
        l1 = l1.mean()
    return l1 + giou_weight * g

