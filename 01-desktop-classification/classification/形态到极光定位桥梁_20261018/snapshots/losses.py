"""Geometry and CenterNet-style detection losses with explicit validity.

This implementation is deliberately independent of the earlier PPCAM metrics.
All boxes are continuous xyxy in 224-input coordinates.  Tangents are axial
double-angle unit vectors; (cos(2 theta), sin(2 theta)).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


class TargetCollisionError(ValueError):
    """Two object centres share a single regression cell; never drop silently."""


def _gaussian_radius(height: float, width: float, minimum_overlap: float = .7) -> int:
    # Three overlap constraints from the original CenterNet target construction.
    a1, b1 = 1., height + width
    c1 = width * height * (1. - minimum_overlap) / (1. + minimum_overlap)
    r1 = (b1 + math.sqrt(max(0., b1 * b1 - 4. * a1 * c1))) / 2.
    a2, b2 = 4., 2. * (height + width)
    c2 = (1. - minimum_overlap) * width * height
    r2 = (b2 + math.sqrt(max(0., b2 * b2 - 4. * a2 * c2))) / 2.
    a3, b3 = 4. * minimum_overlap, -2. * minimum_overlap * (height + width)
    c3 = (minimum_overlap - 1.) * width * height
    r3 = (b3 + math.sqrt(max(0., b3 * b3 - 4. * a3 * c3))) / 2.
    return max(0, int(min(r1, r2, r3)))


def _draw_gaussian(heatmap: Tensor, x: int, y: int, radius: int) -> None:
    diameter = 2 * radius + 1
    axis = torch.arange(-radius, radius + 1, device=heatmap.device, dtype=heatmap.dtype)
    gaussian = torch.exp(-(axis[:, None].square() + axis[None, :].square()) / (2. * (diameter / 6.) ** 2))
    h, w = heatmap.shape
    left, right = min(x, radius), min(w - x - 1, radius)
    top, bottom = min(y, radius), min(h - y - 1, radius)
    region = heatmap[y - top:y + bottom + 1, x - left:x + right + 1]
    kernel = gaussian[radius - top:radius + bottom + 1, radius - left:radius + right + 1]
    torch.maximum(region, kernel, out=region)


def detection_targets(boxes: Sequence, device=None) -> dict[str, Tensor | int]:
    """Create 56-grid targets.  Empty images and empty boxes are supported.

    A same-cell collision raises TargetCollisionError, including image and box
    indices.  Callers may reject/resample synthetic cases; real data must be
    investigated rather than silently discarding one of its labels.
    """
    if len(boxes) < 1:
        raise ValueError("At least one image is required")
    batch_size = len(boxes)
    heatmap = torch.zeros(batch_size, 1, 56, 56, device=device, dtype=torch.float32)
    widths = torch.zeros(batch_size, 2, 56, 56, device=device, dtype=torch.float32)
    offsets = torch.zeros_like(widths)
    valid = torch.zeros_like(heatmap)
    count = 0
    for image_index, records in enumerate(boxes):
        array = torch.as_tensor(records, dtype=torch.float32, device=device)
        if array.numel() == 0:
            continue
        if array.ndim != 2 or array.shape[1] != 4 or not torch.isfinite(array).all():
            raise ValueError(f"Image {image_index}: boxes must be finite [N,4] xyxy")
        if (array < 0).any() or (array > 224).any() or not (array[:, 2:] > array[:, :2]).all():
            raise ValueError(f"Image {image_index}: boxes must have positive area within [0,224]")
        occupied: dict[tuple[int, int], int] = {}
        for box_index, box in enumerate(array):
            wh = box[2:] - box[:2]
            centre = (box[:2] + box[2:]) / 8.
            x, y = int(centre[0].floor()), int(centre[1].floor())
            # Positive boxes contained in the image cannot have centre 224.
            if (x, y) in occupied:
                raise TargetCollisionError(
                    f"Image {image_index}: boxes {occupied[(x, y)]} and {box_index} "
                    f"share output cell ({x},{y}); single-cell wh/offset cannot represent both"
                )
            occupied[(x, y)] = box_index
            radius = _gaussian_radius(float(wh[1] / 4.), float(wh[0] / 4.))
            _draw_gaussian(heatmap[image_index, 0], x, y, radius)
            widths[image_index, :, y, x] = wh
            offsets[image_index, :, y, x] = centre - centre.floor()
            valid[image_index, 0, y, x] = 1.
            count += 1
    return dict(center=heatmap, wh=widths, offset=offsets, regression_valid=valid,
                object_count=count, collision_count=0)


def _focal_loss(logits: Tensor, target: Tensor) -> Tensor:
    # Stable log-sigmoid retains finite losses for large finite logits.
    probability = logits.sigmoid()
    positive = target.eq(1.).to(logits.dtype)
    negative = target.lt(1.).to(logits.dtype)
    positive_term = -F.logsigmoid(logits) * (1. - probability).square() * positive
    negative_term = -F.logsigmoid(-logits) * probability.square() * (1. - target).pow(4) * negative
    return (positive_term.sum() + negative_term.sum()) / positive.sum().clamp_min(1.)


def loss_normalizers(batch: dict, geometry_weight: float = 1.) -> dict[str, float]:
    """Compute once for a full effective batch before splitting microbatches.

    Put this returned dict in each microbatch under ``loss_normalizers`` and
    sum its losses directly.  Do not divide those losses by microbatch count.
    This preserves the exact full-batch objective when object/valid counts vary.
    Without this dict, supervised_loss normalizes its own complete call.
    """
    targets = detection_targets(batch["boxes"], device="cpu")
    normalizers = dict(objects=float(targets["object_count"]),
                       curve_foreground=0., curve_background=0., tangent_valid=0.)
    if geometry_weight > 0:
        curve = torch.as_tensor(batch["curve"], dtype=torch.float32)
        normalizers["curve_foreground"] = float(curve.ge(.5).sum())
        normalizers["curve_background"] = float(curve.lt(.5).sum())
        normalizers["tangent_valid"] = float(torch.as_tensor(batch["tangent_valid"]).sum())
    return normalizers


def _spatial_batch(value: Tensor, channels: int, batch_size: int, name: str, device) -> Tensor:
    value = torch.as_tensor(value, dtype=torch.float32, device=device)
    if value.ndim == 3 and channels == 1:
        value = value.unsqueeze(1)
    if value.shape != (batch_size, channels, 56, 56) or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite [B,{channels},56,56]")
    return value


def supervised_loss(outputs: dict[str, Tensor], batch: dict,
                    geometry_weight: float = 1.) -> tuple[Tensor, dict[str, float | int]]:
    """Detection + optional dense geometric supervision.

    The geometric term is balanced foreground/background BCE plus valid-only
    axial direction loss.  No positive curve pixels or valid directions is safe.
    Losses normalize by actual supervised cells across the complete call, so a
    caller accumulating microbatches should weight/aggregate accordingly.
    """
    if not math.isfinite(geometry_weight) or geometry_weight < 0:
        raise ValueError("geometry_weight must be finite and nonnegative")
    logits = outputs["center_logits"].float()
    if logits.ndim != 4 or logits.shape[1:] != (1, 56, 56):
        raise ValueError("Expected center_logits [B,1,56,56]")
    batch_size, device = logits.shape[0], logits.device
    if len(batch["boxes"]) != batch_size:
        raise ValueError("boxes batch size differs from predictions")
    for name in ("center_logits", "wh", "offset", "curve_logits", "tangent"):
        expected_channels = 2 if name in ("wh", "offset", "tangent") else 1
        if outputs[name].shape != (batch_size, expected_channels, 56, 56) or not torch.isfinite(outputs[name]).all():
            raise ValueError(f"Nonfinite or malformed output {name}")
    targets = detection_targets(batch["boxes"], device=device)
    normalizers = batch.get("loss_normalizers")
    if normalizers is None:
        object_denominator = float(targets["object_count"])
    else:
        if not all(math.isfinite(float(v)) and float(v) >= 0 for v in normalizers.values()):
            raise ValueError("Full-batch loss normalizers must be finite and nonnegative")
        object_denominator = float(normalizers["objects"])
        if object_denominator < targets["object_count"]:
            raise ValueError("Full-batch object count is smaller than this microbatch")
    # Recover the local numerator and apply the common effective-batch count.
    center_loss = (_focal_loss(logits, targets["center"]) * max(1., float(targets["object_count"]))
                   / max(1., object_denominator))
    valid = targets["regression_valid"]
    # wh is in input pixels.  Divide by 224 to keep its scale interpretable.
    wh_error = F.l1_loss(outputs["wh"].float() / 224., targets["wh"] / 224., reduction="none")
    wh_loss = (wh_error * valid).sum() / max(1., object_denominator * 2.)
    offset_error = F.smooth_l1_loss(outputs["offset"].float(), targets["offset"], reduction="none")
    offset_loss = (offset_error * valid).sum() / max(1., object_denominator * 2.)
    curve_loss = outputs["curve_logits"].float().sum() * 0.
    tangent_loss = outputs["tangent"].float().sum() * 0.
    curve_foreground_count = 0
    tangent_valid_count = 0
    if geometry_weight > 0:
        curve = _spatial_batch(batch["curve"], 1, batch_size, "curve", device)
        tangent_truth = _spatial_batch(batch["tangent"], 2, batch_size, "tangent", device)
        tangent_valid = _spatial_batch(batch["tangent_valid"], 1, batch_size, "tangent_valid", device)
        if (curve < 0).any() or (curve > 1).any() or (tangent_valid < 0).any() or (tangent_valid > 1).any():
            raise ValueError("Curve probabilities and tangent validity must lie in [0,1]")
        foreground = curve.ge(.5).float()
        background = 1. - foreground
        bce = F.binary_cross_entropy_with_logits(outputs["curve_logits"].float(), curve, reduction="none")
        foreground_denominator = float(foreground.sum()) if normalizers is None else float(normalizers["curve_foreground"])
        background_denominator = float(background.sum()) if normalizers is None else float(normalizers["curve_background"])
        tangent_denominator = float(tangent_valid.sum()) if normalizers is None else float(normalizers["tangent_valid"])
        if (foreground_denominator < float(foreground.sum()) or background_denominator < float(background.sum())
                or tangent_denominator < float(tangent_valid.sum())):
            raise ValueError("Full-batch geometry counts are smaller than this microbatch")
        present = float(foreground_denominator > 0) + float(background_denominator > 0)
        curve_loss = ((bce * foreground).sum() / max(1., foreground_denominator)
                      + (bce * background).sum() / max(1., background_denominator)) / max(1., present)
        target_norm = tangent_truth.square().sum(dim=1, keepdim=True).sqrt()
        if ((target_norm - 1.).abs() * tangent_valid > .01).any():
            raise ValueError("Valid tangent targets must be double-angle unit vectors")
        cosine = (outputs["tangent"].float() * tangent_truth).sum(dim=1, keepdim=True).clamp(-1., 1.)
        tangent_loss = ((1. - cosine) * tangent_valid).sum() / max(1., tangent_denominator)
        curve_foreground_count = int(foreground.sum())
        tangent_valid_count = int(tangent_valid.sum())
    loss = center_loss + 10. * wh_loss + offset_loss + geometry_weight * (curve_loss + tangent_loss)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite supervised loss")
    metrics = dict(loss=float(loss.detach()), center=float(center_loss.detach()), wh=float(wh_loss.detach()),
                   offset=float(offset_loss.detach()), curve=float(curve_loss.detach()),
                   tangent=float(tangent_loss.detach()), object_count=targets["object_count"],
                   collision_count=targets["collision_count"], curve_foreground_count=curve_foreground_count,
                   tangent_valid_count=tangent_valid_count)
    return loss, metrics


def masked_reconstruction_loss(outputs: dict[str, Tensor], clean_images: Tensor,
                               mask: Tensor, normalizer: float | None = None) -> tuple[Tensor, dict[str, float]]:
    """Masked grayscale L1, adapting decoder/detail branches only.

    mask=1 denotes a hidden image region.  A 224 or 56 grid is accepted and
    resized with area coverage.  Empty masks raise rather than silently training
    on an unmasked image.  Encoder input masking is the caller's responsibility.
    """
    predicted = outputs["reconstruction"].float()
    if clean_images.ndim != 4 or clean_images.shape[1:] != (3, 224, 224):
        raise ValueError("clean_images must be RGB [B,3,224,224] in [0,1]")
    clean = clean_images.to(device=predicted.device, dtype=torch.float32)
    if not torch.isfinite(clean).all() or (clean < 0).any() or (clean > 1).any():
        raise ValueError("clean_images must be finite floats in [0,1]")
    gray = (clean * clean.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
    truth = F.interpolate(gray, (56, 56), mode="area")
    mask = torch.as_tensor(mask, device=predicted.device, dtype=torch.float32)
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.ndim != 4 or mask.shape[:2] != (len(clean), 1) or tuple(mask.shape[-2:]) not in ((56, 56), (224, 224)):
        raise ValueError("mask must be [B,1,56,56] or [B,1,224,224]")
    if not torch.isfinite(mask).all() or (mask < 0).any() or (mask > 1).any():
        raise ValueError("mask must be finite in [0,1]")
    mask = F.interpolate(mask, (56, 56), mode="area")
    if mask.sum() <= 0:
        raise ValueError("At least one masked cell is required")
    if predicted.shape != truth.shape or not torch.isfinite(predicted).all():
        raise ValueError("Malformed or nonfinite reconstruction")
    denominator = float(mask.sum()) if normalizer is None else float(normalizer)
    if not math.isfinite(denominator) or denominator < float(mask.sum()):
        raise ValueError("Reconstruction normalizer must cover this microbatch's masked cells")
    loss = ((predicted - truth).abs() * mask).sum() / denominator
    return loss, dict(reconstruction=float(loss.detach()), masked_fraction=float(mask.mean()))
