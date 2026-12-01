"""Box regression losses (SmoothL1 + IoU)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def smooth_l1(pred: torch.Tensor, target: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    return F.smooth_l1_loss(pred, target, beta=beta)


def iou_loss(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    x0 = torch.maximum(pred_boxes[:, 0], gt_boxes[:, 0])
    y0 = torch.maximum(pred_boxes[:, 1], gt_boxes[:, 1])
    x1 = torch.minimum(pred_boxes[:, 2], gt_boxes[:, 2])
    y1 = torch.minimum(pred_boxes[:, 3], gt_boxes[:, 3])
    inter = (x1 - x0).clamp_min(0) * (y1 - y0).clamp_min(0)
    ap = ((pred_boxes[:, 2] - pred_boxes[:, 0]).clamp_min(0)
          * (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp_min(0))
    ag = ((gt_boxes[:, 2] - gt_boxes[:, 0]).clamp_min(0)
          * (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp_min(0))
    union = ap + ag - inter
    return 1.0 - (inter / union.clamp_min(1e-9)).mean()


def total(pred_delta, target_delta, pred_boxes, gt_boxes, beta=0.1, lam_iou=0.5):
    return smooth_l1(pred_delta, target_delta, beta) + lam_iou * iou_loss(pred_boxes, gt_boxes)
