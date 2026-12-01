"""Deterministic, label-free geometric hints for the isolated PPCAM experiment.

These are deliberately *heuristic image features*, not vortex ground truth, a
segmentation model, or a guarantee that a curved bright arc is a vortex.  They do
not close curves, join components, remove field-of-view edges, or impose a vortex
centre.  A bright ridge is a local intensity maximum across a line; it need not
exceed a per-image intensity threshold.

``compute_geometry`` uses scale-normalised Gaussian Hessians at sigma 2, 4 and 8
pixels.  A fixed response scale in the [0, 1] intensity domain limits the response
to arbitrarily weak noise.  There is no per-image min/max normalisation.  The
scale and contrast choices are experimental priors and must be disclosed and
validated on auroral images.  In particular, very dim or very broad structures
can be missed.  Reflect padding retains the whole field of view but can introduce
boundary artefacts, so border responses are not independent evidence of a ridge.

The five output channels are, in order:
    ridge, ridge*cos(2*tangent), ridge*sin(2*tangent),
    ridge*coherence, ridge*coherence*soft_bending.

Double-angle directions describe an *axis*: reversing a tangent leaves the
features unchanged.  Bending measures local directional change, not physical
vorticity or a class score.  Every hint is detached FP32.  No trainable module,
SciPy, scikit-image, annotation, or original model source is needed here.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F


CHANNEL_NAMES = (
    "ridge",
    "ridge_cos2t",
    "ridge_sin2t",
    "coherence_weighted",
    "bend_weighted",
)
HESSIAN_SIGMAS = (2.0, 4.0, 8.0)
# Fixed in the [0, 1] image-intensity domain; never estimated from test labels.
RESPONSE_SCALE = 0.04
RIDGE_RATIO_BETA = 0.5
_EPS = 1e-8


@lru_cache(maxsize=32)
def _kernels(sigma: float, device_string: str) -> Tuple[Tensor, Tensor]:
    """Separable Gaussian/derivative kernels with zero DC derivative response."""
    device = torch.device(device_string)
    radius = int(math.ceil(3.0 * sigma))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    g = torch.exp(-0.5 * (x / sigma).square())
    g = g / g.sum()
    d1 = -x * g / sigma**2
    d1 = d1 / (-(x * d1).sum())
    d2 = (x.square() - sigma**2) * g / sigma**4
    # Finite support otherwise gives a small non-zero response to flat images.
    d2 = d2 - d2.sum() * g
    d2 = d2 * (2.0 / (x.square() * d2).sum())
    horizontal = torch.stack((g, d1, d2))[:, None, None, :]
    # x-smoothed channels are g, d/dx, d2/dx2; combine with d2/dy2,
    # d/dy and g respectively to obtain yy, xy and xx in a grouped pass.
    vertical = torch.stack((d2, d1, g))[:, None, :, None]
    return horizontal, vertical


def _hessian(image: Tensor, sigma: float) -> Tuple[Tensor, Tensor, Tensor]:
    horizontal, vertical = _kernels(sigma, str(image.device))
    radius = horizontal.shape[-1] // 2
    # Reflect padding cannot extend further than an image dimension.  Replicate
    # is a defined fallback for tiny unit-test images; ordinary 440px inputs use
    # reflect at every scale, with no field-of-view crop.
    x_mode = "reflect" if image.shape[-1] > radius else "replicate"
    y_mode = "reflect" if image.shape[-2] > radius else "replicate"
    out = F.conv2d(F.pad(image, (radius, radius, 0, 0), mode=x_mode), horizontal)
    out = F.conv2d(
        F.pad(out, (0, 0, radius, radius), mode=y_mode), vertical, groups=3
    )
    out = out * sigma**2
    yy, xy, xx = out[:, 0:1], out[:, 1:2], out[:, 2:3]
    return xx, xy, yy


def _spatial_derivatives(field: Tensor) -> Tuple[Tensor, Tensor]:
    padded = F.pad(field, (1, 1, 1, 1), mode="replicate")
    dx = 0.5 * (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2])
    dy = 0.5 * (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1])
    return dx, dy


@torch.no_grad()
@torch.autocast(device_type="cuda", enabled=False)
@torch.autocast(device_type="cpu", enabled=False)
def compute_geometry(inputs: Tensor, patch_size: int = 22) -> Dict[str, Tensor]:
    """Return detached FP32 ``full`` Bx5xHxW and ``grid`` Bx5x(H/p)x(W/p).

    ``inputs`` must be a finite, normalised grayscale Bx1xHxW tensor in [-1, 1].
    Values outside this range are clipped (e.g. tiny interpolation overshoot).
    H and W must be divisible by ``patch_size`` so average pooling has the same
    patch boundaries as the model; silently discarding partial edge patches
    would be unsafe.  Typical PPCAM input is 440px with p=22, giving a 20x20 grid.

    Channels 1 and 2 are signed in [-1, 1]; all others are in [0, 1].  Low
    contrast, low anisotropy and disagreements between scales attenuate the
    hints.  Constant images, including uniformly bright images, yield zeros.
    Caller-controlled torch thread limits are recommended for CPU workloads;
    this library does not mutate process-wide thread or determinism settings.
    """
    if inputs.ndim != 4 or inputs.shape[1] != 1:
        raise ValueError("inputs must have shape [B, 1, H, W]")
    if inputs.shape[0] < 1 or min(inputs.shape[-2:]) < 2:
        raise ValueError("inputs must contain non-empty images at least 2x2")
    if not isinstance(patch_size, int) or isinstance(patch_size, bool) or patch_size < 1:
        raise ValueError("patch_size must be a positive integer")
    if any(size % patch_size for size in inputs.shape[-2:]):
        raise ValueError("H and W must be divisible by patch_size")
    image = inputs.detach().to(dtype=torch.float32)
    if not torch.isfinite(image).all():
        raise ValueError("inputs must be finite")
    image = (image.clamp(-1.0, 1.0) + 1.0) * 0.5

    ridge_list, cos_list, sin_list, coherence_list = [], [], [], []
    for sigma in HESSIAN_SIGMAS:
        xx, xy, yy = _hessian(image, sigma)
        difference = xx - yy
        delta2 = torch.sqrt(difference.square() + 4.0 * xy.square())
        eigen_low = 0.5 * (xx + yy - delta2)
        eigen_high = 0.5 * (xx + yy + delta2)
        major = (-eigen_low).clamp_min(0.0)
        minor = eigen_high.abs()
        # This floor only removes FP32 convolution residue on constant fields;
        # meaningful contrast uses the smooth response below, not a binary mask.
        major = torch.where(major > 1e-6, major, torch.zeros_like(major))
        ratio = minor / (major + _EPS)
        anisotropy = (1.0 - ratio).clamp(0.0, 1.0)
        bright_line = (eigen_low < 0) & (minor <= major)
        response = -torch.expm1(-(major / RESPONSE_SCALE).square())
        response = response * torch.exp(-0.5 * (ratio / RIDGE_RATIO_BETA).square())
        response = response * bright_line.to(response.dtype)
        # For a bright line, the high-eigenvalue axis is the tangent.  For a
        # horizontal line xx=0, yy<0 -> cos(2t)=+1; a vertical line gives -1.
        cos2t = difference / delta2.clamp_min(_EPS)
        sin2t = 2.0 * xy / delta2.clamp_min(_EPS)
        ridge_list.append(response.clamp(0.0, 1.0))
        cos_list.append(cos2t)
        sin_list.append(sin2t)
        coherence_list.append(anisotropy)

    responses = torch.stack(ridge_list, dim=0)
    weights = responses.square()
    weight_sum = weights.sum(dim=0)
    cos_average = (weights * torch.stack(cos_list)).sum(dim=0) / weight_sum.clamp_min(_EPS)
    sin_average = (weights * torch.stack(sin_list)).sum(dim=0) / weight_sum.clamp_min(_EPS)
    agreement = torch.sqrt(cos_average.square() + sin_average.square()).clamp(0.0, 1.0)
    cos2t = cos_average / agreement.clamp_min(_EPS)
    sin2t = sin_average / agreement.clamp_min(_EPS)
    ridge = responses.amax(dim=0)
    coherence = (weights * torch.stack(coherence_list)).sum(dim=0) / weight_sum.clamp_min(_EPS)
    coherence = (coherence * agreement).clamp(0.0, 1.0)

    # Confidence-weighted smoothing avoids interpreting the undefined direction
    # of dark pixels as curve turning.  The Gaussian Hessian has already set a
    # minimum geometric scale; this 3x3 average only stabilises the local axis.
    local_mass = F.avg_pool2d(F.pad(ridge, (1, 1, 1, 1), mode="replicate"), 3, 1)
    local_cos = F.avg_pool2d(F.pad(ridge * cos2t, (1, 1, 1, 1), mode="replicate"), 3, 1)
    local_sin = F.avg_pool2d(F.pad(ridge * sin2t, (1, 1, 1, 1), mode="replicate"), 3, 1)
    local_cos = local_cos / local_mass.clamp_min(_EPS)
    local_sin = local_sin / local_mass.clamp_min(_EPS)
    local_norm = torch.sqrt(local_cos.square() + local_sin.square())
    local_cos = local_cos / local_norm.clamp_min(_EPS)
    local_sin = local_sin / local_norm.clamp_min(_EPS)
    dx_cos, dy_cos = _spatial_derivatives(local_cos)
    dx_sin, dy_sin = _spatial_derivatives(local_sin)
    theta = 0.5 * torch.atan2(local_sin, local_cos)
    tangent_x, tangent_y = torch.cos(theta), torch.sin(theta)
    dcos = tangent_x * dx_cos + tangent_y * dy_cos
    dsin = tangent_x * dx_sin + tangent_y * dy_sin
    curvature = 0.5 * (local_cos * dsin - local_sin * dcos).abs()
    # Turning over roughly one patch is a bounded descriptive feature.  It is
    # not a vortex score; ordinary bent arcs can legitimately have high values.
    bending = -torch.expm1(-((curvature * patch_size) / 0.6).square())
    bending = bending * local_norm.clamp(0.0, 1.0)
    full = torch.cat(
        (ridge, ridge * cos2t, ridge * sin2t, ridge * coherence, ridge * coherence * bending),
        dim=1,
    )
    full = torch.nan_to_num(full).clamp(-1.0, 1.0).contiguous()
    grid = F.avg_pool2d(full, kernel_size=patch_size, stride=patch_size)
    return {"full": full, "grid": grid}


@torch.no_grad()
@torch.autocast(device_type="cuda", enabled=False)
@torch.autocast(device_type="cpu", enabled=False)
def build_connection_bias(grid: Tensor, include_cls: bool = True, radius: float = 2.5) -> Tensor:
    """Return bounded local geometric affinity Bx1xLxL for *additive* attention.

    L is Hgrid*Wgrid plus an optional leading CLS token.  The CLS row/column and
    diagonal are zero.  Only patch pairs within ``radius`` patch units have a
    non-zero value.  Endpoint ridge/coherence confidence gates the bias; axial
    tangent compatibility with their displacement is soft, so curved paths are
    allowed.  This is never a hard attention mask, a required connection, or a
    replacement for learned attention: distant or geometrically unsupported
    patch interactions remain available through the original attention logits.

    All operations are detached FP32.  Pooling orientations across a patch can
    cancel crossing arcs; this conservatively weakens their bias.  Values are
    heuristic affinities, not calibrated probabilities or topology labels.
    """
    if grid.ndim != 4 or grid.shape[1] != 5 or min(grid.shape[0], *grid.shape[-2:]) < 1:
        raise ValueError("grid must have shape [B, 5, Hgrid, Wgrid]")
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    values = grid.detach().to(dtype=torch.float32)
    if not torch.isfinite(values).all():
        raise ValueError("grid must be finite")
    batch, _, height, width = values.shape
    ridge = values[:, 0].flatten(1).clamp(0.0, 1.0)
    x_axis = values[:, 1].flatten(1)
    y_axis = values[:, 2].flatten(1)
    axis_norm = torch.sqrt(x_axis.square() + y_axis.square())
    cos2t, sin2t = x_axis / axis_norm.clamp_min(_EPS), y_axis / axis_norm.clamp_min(_EPS)
    axis_confidence = (axis_norm / ridge.clamp_min(_EPS)).clamp(0.0, 1.0)
    reliable = values[:, 3].flatten(1).clamp(0.0, 1.0) * axis_confidence
    # Invalid handcrafted inputs must not create a connection from zero ridge.
    reliable = torch.minimum(reliable, ridge)
    ys, xs = torch.meshgrid(
        torch.arange(height, device=values.device, dtype=torch.float32),
        torch.arange(width, device=values.device, dtype=torch.float32), indexing="ij",
    )
    x, y = xs.flatten(), ys.flatten()
    dx, dy = x[None, :] - x[:, None], y[None, :] - y[:, None]
    distance2 = dx.square() + dy.square()
    disp_cos2 = (dx.square() - dy.square()) / distance2.clamp_min(_EPS)
    disp_sin2 = (2.0 * dx * dy) / distance2.clamp_min(_EPS)
    align_i = cos2t[:, :, None] * disp_cos2 + sin2t[:, :, None] * disp_sin2
    align_j = cos2t[:, None, :] * disp_cos2 + sin2t[:, None, :] * disp_sin2
    # No orientation cutoff: even a perpendicular endpoint has a small soft
    # compatibility, and bending need not conform to a straight-line template.
    alignment = torch.exp(0.75 * (align_i + align_j - 2.0))
    proximity = torch.exp(-0.5 * distance2 / radius**2)
    local = ((distance2 > 0) & (distance2 <= radius**2)).to(values.dtype)
    bias = reliable[:, :, None] * reliable[:, None, :] * alignment * proximity * local
    bias = torch.nan_to_num(bias).clamp(0.0, 1.0)
    if include_cls:
        result = values.new_zeros((batch, 1, height * width + 1, height * width + 1))
        result[:, 0, 1:, 1:] = bias
        return result
    return bias[:, None]
