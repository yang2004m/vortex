"""Torch-only spatial structure modules for the isolated morphology comparison.

Sources inspected 2026-10-17 (primary sources):
* Qi et al., ICCV 2023, sec. 3.1, equations (2)--(5):
  https://arxiv.org/html/2307.08388v2
* Authors' DSConv implementation, pinned upstream revision:
  https://github.com/YaoleiQi/DSCNet/blob/0e35b2b6ea748a5e8ce7557ea3e580b9951471d6/DSCNet_2D_opensource/Code/DRIVE/S3_DSConv_pro.py
* Cohen and Welling, ICML 2016, equations (10)--(11), sec. 6.3:
  https://proceedings.mlr.press/v48/cohenc16.pdf

The snake operator below is an independent 2-D adaptation of center-out
orthogonal cumulative offsets. It uses explicit four-corner bilinear sampling
equivalent to grid_sample with pixel-center normalization and border padding,
fixed-order offset addition, and optional activation recomputation. It is not the complete DSCNet, its multiview
fusion scheme, or its topological loss. The C4 implementation uses transformed
shared kernels and relative orientation indices, not rotation augmentation.
SoftGridGraph is an original local grid-message baseline; it is not Relationformer
and does not estimate a verified arc skeleton or explicit topological graph.

All public blocks map [B, in_channels, H, W] to [B, out_channels, H, W].
No pretrained weights, image packages, geometric extensions, or CUDA are needed.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _positive_channels(in_channels: int, out_channels: int) -> None:
    if in_channels < 1 or out_channels < 1:
        raise ValueError("Channel counts must be positive.")


class _SafeGroupNorm(nn.GroupNorm):
    """GroupNorm extended to its well-defined single-value group limit.

    PyTorch rejects B=1 with one value per group. Its biased variance formula
    still defines that case: mean equals the value, variance is zero, and the
    normalized result is zero. Keep zero-gradient connections to input/scale.
    """

    def forward(self, x: Tensor) -> Tensor:
        values_per_group = (x.shape[1] // self.num_groups) * math.prod(x.shape[2:])
        if values_per_group == 1:
            zero = x - x
            if not self.affine:
                return zero
            shape = (1, -1) + (1,) * (x.ndim - 2)
            return zero * self.weight.reshape(shape) + self.bias.reshape(shape)
        return super().forward(x)


def _norm(channels: int) -> nn.GroupNorm:
    return _SafeGroupNorm(math.gcd(channels, 8), channels)


def _check_image(x: Tensor, channels: int) -> None:
    if x.ndim != 4 or x.shape[1] != channels or min(x.shape[-2:]) < 1:
        raise ValueError(f"Expected [B, {channels}, H, W] with positive H and W.")
    if not x.is_floating_point():
        raise TypeError("Input features must have a floating point dtype.")


def bilinear_sample_border(x: Tensor, coordinates: Tensor) -> Tensor:
    """Sample [B,C,H,W] at [B,Ho,Wo,2] PIXEL (x,y) coordinates.

    This is the explicit four-corner form of grid_sample(mode='bilinear',
    padding_mode='border', align_corners=False) with normalized positions
    2*(pixel+0.5)/size-1. Unlike its CUDA backward, this path supports strict
    torch.use_deterministic_algorithms(True): torch.gather has a deterministic
    CUDA backward implementation in PyTorch 2.5.1. All four gather operations
    and coordinate weights remain differentiable. No rounding of coordinates
    is used apart from selecting the four integer corners.

    Border coordinate gradients are zero AT as well as beyond the boundary,
    matching ATen's clip_coordinates_set_grad in GridSampler.cuh; torch.clamp
    alone uses a different derivative at an exact boundary. Nonfinite sampling
    positions are intentionally unsupported. Low precision inputs sample in
    float32 and return their original dtype.
    """
    if x.ndim != 4 or coordinates.ndim != 4 or coordinates.shape[-1] != 2:
        raise ValueError("Expected features [B,C,H,W] and coordinates [B,Ho,Wo,2].")
    if coordinates.shape[0] != x.shape[0] or min(x.shape[-2:]) < 1:
        raise ValueError("Coordinate batch must match features, with positive H and W.")
    b, c, h, w = x.shape
    ho, wo = coordinates.shape[1:3]
    work = x if x.dtype in (torch.float32, torch.float64) else x.float()
    with torch.autocast(device_type=x.device.type, enabled=False):
        positions = coordinates.to(dtype=work.dtype)
        raw_x, raw_y = positions.unbind(dim=-1)
        # The detached branch implements zero coordinate gradient on the closed
        # boundary. Interior coordinates retain their full gradient graph.
        px = torch.where((raw_x > 0) & (raw_x < w - 1), raw_x, raw_x.detach().clamp(0, w - 1))
        py = torch.where((raw_y > 0) & (raw_y < h - 1), raw_y, raw_y.detach().clamp(0, h - 1))
        x0, y0 = px.floor().long(), py.floor().long()
        x1, y1 = (x0 + 1).clamp(max=w - 1), (y0 + 1).clamp(max=h - 1)
        dx, dy = (px - x0).unsqueeze(1), (py - y0).unsqueeze(1)
        flat = work.flatten(2)

        def corner(ix: Tensor, iy: Tensor) -> Tensor:
            index = (iy * w + ix).reshape(b, 1, ho * wo).expand(-1, c, -1)
            return torch.gather(flat, dim=2, index=index).reshape(b, c, ho, wo)

        top = corner(x0, y0) * (1.0 - dx) + corner(x1, y0) * dx
        bottom = corner(x0, y1) * (1.0 - dx) + corner(x1, y1) * dx
        result = top * (1.0 - dy) + bottom * dy
    return result.to(dtype=x.dtype)


def deterministic_bilinear_resize(x: Tensor, size: tuple[int, int]) -> Tensor:
    """Bilinear align_corners=False resize using deterministic gather sampling."""
    if x.ndim != 4 or len(size) != 2 or min(size) < 1:
        raise ValueError("Expected [B,C,H,W] features and a positive (Hout,Wout).")
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    h, w = x.shape[-2:]
    ho, wo = size
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    py = (torch.arange(ho, device=x.device, dtype=dtype) + 0.5) * (h / ho) - 0.5
    px = (torch.arange(wo, device=x.device, dtype=dtype) + 0.5) * (w / wo) - 0.5
    yy, xx = torch.meshgrid(py, px, indexing="ij")
    coordinates = torch.stack((xx, yy), dim=-1).unsqueeze(0).expand(x.shape[0], -1, -1, -1)
    return bilinear_sample_border(x, coordinates)


def deterministic_adaptive_avg_pool2d(x: Tensor, size: tuple[int, int]) -> Tensor:
    """Adaptive rectangular-bin averaging with a deterministic CUDA backward.

    Integer downsampling uses ordinary avg_pool2d. Other sizes use separable
    explicit bin means with the same floor(start)/ceil(end) convention as
    adaptive_avg_pool2d, avoiding its nondeterministic CUDA backward. No dense
    pairwise node or spatial matrix is constructed.
    """
    if x.ndim != 4 or len(size) != 2 or min(size) < 1:
        raise ValueError("Expected [B,C,H,W] features and a positive output grid.")
    h, w = x.shape[-2:]
    ho, wo = size
    if h % ho == 0 and w % wo == 0:
        return F.avg_pool2d(x, kernel_size=(h // ho, w // wo), stride=(h // ho, w // wo))
    columns = []
    for j in range(wo):
        start, end = j * w // wo, ((j + 1) * w + wo - 1) // wo
        columns.append(x[..., start:end].mean(dim=-1))
    pooled_width = torch.stack(columns, dim=-1)
    rows = []
    for i in range(ho):
        start, end = i * h // ho, ((i + 1) * h + ho - 1) // ho
        rows.append(pooled_width[..., start:end, :].mean(dim=-2))
    return torch.stack(rows, dim=-2)


class DynamicSnakeConv2d(nn.Module):
    """One horizontal or vertical continuous snake correlation.

    For a horizontal snake, tap t has x displacement t-center and a learned
    y displacement obtained by summing tanh-bounded steps from the center.
    The vertical snake exchanges x and y. Each outward orthogonal step is in
    [-1, 1] pixels, the center is exactly fixed, and the displacement of a tap
    at radius r is bounded by r pixels. Learned weights contract input channels
    and taps as an ordinary line correlation would. Kernels are initially
    straight because the offset predictor starts at zero.

    sampling_coordinates returns PIXEL coordinates in (x, y) order. Sampling
    is equivalent to (2*(p+0.5)/size-1), align_corners=False, bilinear mode,
    and border padding, including when a spatial dimension is one. Explicit
    gather sampling and fixed-order addition permit strict CUDA determinism.
    Training recomputes
    sampling activations by default, avoiding a retained [B,C,K,H,W] tensor.
    Half/bfloat16 sampling is evaluated in float32 and cast back to input dtype.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        axis: str = "horizontal",
        memory_efficient: bool = True,
    ) -> None:
        super().__init__()
        _positive_channels(in_channels, out_channels)
        if kernel_size < 3 or kernel_size % 2 != 1:
            raise ValueError("kernel_size must be an odd integer >= 3.")
        if axis not in ("horizontal", "vertical"):
            raise ValueError("axis must be 'horizontal' or 'vertical'.")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.axis = axis
        self.memory_efficient = memory_efficient
        # No unused offset-predictor channel for the fixed center tap.
        self.offset_conv = nn.Conv2d(in_channels, kernel_size - 1, 3, padding=1)
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

    def accumulate_offsets(self, bounded_steps: Tensor) -> Tensor:
        """Insert the fixed center and accumulate outward; [B,K-1,H,W]->[B,K,H,W].

        Steps are ordered by tap position with the center omitted. This helper
        assumes already bounded steps; predict_offsets supplies tanh bounds.
        Each side is summed in a fixed center-out order; floating point cumsum
        is avoided because PyTorch 2.5.1 rejects it on strict deterministic CUDA.
        """
        if bounded_steps.ndim != 4 or bounded_steps.shape[1] != self.kernel_size - 1:
            raise ValueError("Expected [B, kernel_size-1, H, W] steps.")
        center = self.kernel_size // 2
        fixed_center = torch.zeros_like(bounded_steps[:, 0])
        left, right = [], []
        running = fixed_center
        for index in range(center - 1, -1, -1):
            running = running + bounded_steps[:, index]
            left.append(running)
        running = fixed_center
        for index in range(center, self.kernel_size - 1):
            running = running + bounded_steps[:, index]
            right.append(running)
        return torch.stack(list(reversed(left)) + [fixed_center] + right, dim=1)

    def predict_offsets(self, x: Tensor) -> Tensor:
        """Return cumulative orthogonal offsets, in pixels, with zero center."""
        return self.accumulate_offsets(torch.tanh(self.offset_conv(x)))

    def sampling_coordinates(self, x: Tensor, offsets: Tensor | None = None) -> Tensor:
        """Return unclipped [B,K,H,W,2] pixel positions for numerical auditing."""
        _check_image(x, self.in_channels)
        offsets = self.predict_offsets(x) if offsets is None else offsets
        b, _, h, w = x.shape
        if tuple(offsets.shape) != (b, self.kernel_size, h, w):
            raise ValueError("offsets must have shape [B, kernel_size, H, W].")
        coord_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        offsets = offsets.to(dtype=coord_dtype)
        yy, xx = torch.meshgrid(
            torch.arange(h, device=x.device, dtype=coord_dtype),
            torch.arange(w, device=x.device, dtype=coord_dtype),
            indexing="ij",
        )
        tap = torch.arange(self.kernel_size, device=x.device, dtype=coord_dtype)
        tap = (tap - self.kernel_size // 2).view(1, -1, 1, 1)
        if self.axis == "horizontal":
            x_coord = (xx[None, None] + tap).expand(b, -1, h, w)
            y_coord = yy[None, None] + offsets
        else:
            x_coord = xx[None, None] + offsets
            y_coord = (yy[None, None] + tap).expand(b, -1, h, w)
        return torch.stack((x_coord, y_coord), dim=-1)

    def _sample_and_contract(self, x: Tensor, coordinates: Tensor) -> Tensor:
        b, _, h, w = x.shape
        # grid_sample on CPU does not implement half/bfloat16. Float32 coordinates
        # also avoid losing subpixel offsets at high-resolution under AMP.
        work = x if x.dtype in (torch.float32, torch.float64) else x.float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            result = work.new_zeros((b, self.out_channels, h, w))
            for tap in range(self.kernel_size):
                sample = bilinear_sample_border(work, coordinates[:, tap])
                tap_weight = self.weight[:, :, tap, None, None].to(work.dtype)
                result = result + F.conv2d(sample, tap_weight)
            result = result + self.bias.to(work.dtype)[None, :, None, None]
        return result.to(x.dtype)

    def forward(self, x: Tensor) -> Tensor:
        coordinates = self.sampling_coordinates(x)
        if self.memory_efficient and self.training and torch.is_grad_enabled():
            return checkpoint(self._sample_and_contract, x, coordinates, use_reentrant=False)
        return self._sample_and_contract(x, coordinates)


class DynamicSnakeBlock(nn.Module):
    """Fuse two independently learned snake axes and a pointwise local path."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7) -> None:
        super().__init__()
        self.horizontal = DynamicSnakeConv2d(in_channels, out_channels, kernel_size, "horizontal")
        self.vertical = DynamicSnakeConv2d(in_channels, out_channels, kernel_size, "vertical")
        self.local = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.norm = _norm(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        fused = self.local(x) + (self.horizontal(x) + self.vertical(x)) / math.sqrt(2.0)
        return F.silu(self.norm(fused))


class C4LiftingConv2d(nn.Module):
    """Scalar->regular correlation with four rotated copies of ONE kernel.

    Output shape is [B,C,4,H,W]. For torch.rot90(input,r), orientation g becomes
    rot90(original[:, :, (g-r)%4],r). Bias is shared across all orientations.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        _positive_channels(in_channels, out_channels)
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("C4 kernels must have positive odd size.")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.padding = kernel_size // 2
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        _check_image(x, self.in_channels)
        weight = torch.cat([torch.rot90(self.weight, g, (-2, -1)) for g in range(4)], dim=0)
        y = F.conv2d(x, weight, self.bias.repeat(4), padding=self.padding)
        return y.reshape(x.shape[0], 4, self.out_channels, *y.shape[-2:]).transpose(1, 2)


class C4GroupConv2d(nn.Module):
    """Regular->regular p4 correlation, with relative input orientation h-g.

    Y_g = sum_h corr(X_h, rot90(W_{(h-g) mod 4}, g)). This is the discrete
    group correlation, evaluated by expanding shared weights into one conv2d.
    Isotropic zero padding and odd centered kernels commute with quarter turns.
    Both input and output use [B,C,4,H,W], including rectangular spatial grids.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        _positive_channels(in_channels, out_channels)
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("C4 kernels must have positive odd size.")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.padding = kernel_size // 2
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, 4, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 5 or x.shape[1:3] != (self.in_channels, 4):
            raise ValueError(f"Expected [B, {self.in_channels}, 4, H, W].")
        expanded = []
        for g in range(4):
            # roll(...,+g)[h] = W[h-g]; rotate only the spatial kernel axes.
            rotated = torch.rot90(torch.roll(self.weight, g, dims=2), g, (-2, -1))
            expanded.append(rotated.flatten(1, 2))
        weight = torch.cat(expanded, dim=0)
        y = F.conv2d(x.flatten(1, 2), weight, self.bias.repeat(4), padding=self.padding)
        return y.reshape(x.shape[0], 4, self.out_channels, *y.shape[-2:]).transpose(1, 2)


class _C4Norm(nn.Module):
    """GroupNorm with one affine parameter per field, shared over orientations."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = _norm(channels)

    def forward(self, x: Tensor) -> Tensor:
        b, c, g, h, w = x.shape
        return self.norm(x.reshape(b, c, g * h, w)).reshape(b, c, g, h, w)


class C4EquivariantBlock(nn.Module):
    """Scalar->regular->regular->scalar, exactly C4 equivariant up to roundoff.

    A regular field has four orientation planes. ceil(out_channels/4) fields
    keep intermediate activation width near out_channels. Shared field norms
    and SiLU preserve the regular action. Mean over orientation removes the
    orientation index while preserving the SPATIAL rotation of the output;
    it does not globally average positions. The scalar 1x1 projection and norm
    also commute with rotations. Arbitrary angles/reflections are not claimed.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        _positive_channels(in_channels, out_channels)
        hidden = max(1, (out_channels + 3) // 4)
        self.lift = C4LiftingConv2d(in_channels, hidden)
        self.lift_norm = _C4Norm(hidden)
        self.group_conv = C4GroupConv2d(hidden, hidden)
        self.group_norm = _C4Norm(hidden)
        self.project = nn.Conv2d(hidden, out_channels, 1, bias=False)
        self.output_norm = _norm(out_channels)

    def forward_regular(self, x: Tensor) -> Tensor:
        """Expose the orientation field to verify its regular representation."""
        z = F.silu(self.lift_norm(self.lift(x)))
        return F.silu(self.group_norm(self.group_conv(z)))

    def forward(self, x: Tensor) -> Tensor:
        scalar = self.forward_regular(x).mean(dim=2)
        return F.silu(self.output_norm(self.project(scalar)))


class SoftGridGraph(nn.Module):
    """Content/geometry-compatible messages on a default 20x20 node grid.

    Adaptive average pooling supplies grid nodes. Every step attends only to a
    node and its eight valid neighbors, using learned query/key compatibility
    plus an MLP of relative (unit dx, unit dy, distance/sqrt(2)). Invalid padded
    neighbors have exactly zero attention; valid weights sum to one even at
    edges. Message/value and residual update projections are learned. The same
    operator is reused for each step. The node change is bilinearly restored
    and added to the spatial 1x1 projection, retaining full-resolution detail.
    Complexity is O(B*C*9*400) for neighborhood tensors, not O((H*W)^2).

    This soft grid relation baseline has no skeleton labels, object queries,
    edge supervision, or claim of recovered physical/topological connectivity.
    Direction-dependent parameters do not enforce rotation equivariance here.
    """

    def __init__(
        self, in_channels: int, out_channels: int, steps: int = 2,
        *, grid_size: int = 20,
    ) -> None:
        super().__init__()
        _positive_channels(in_channels, out_channels)
        if steps < 0 or not isinstance(steps, int):
            raise ValueError("steps must be a nonnegative integer.")
        if grid_size < 1 or not isinstance(grid_size, int):
            raise ValueError("grid_size must be a positive integer.")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.steps, self.grid_size = steps, grid_size
        self.input_proj = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.query = nn.Conv2d(out_channels, out_channels, 1, bias=False)
        self.key = nn.Conv2d(out_channels, out_channels, 1, bias=False)
        self.value = nn.Conv2d(out_channels, out_channels, 1, bias=False)
        self.update = nn.Conv2d(out_channels, out_channels, 1, bias=False)
        self.edge_compatibility = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
        features = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                distance = math.hypot(dx, dy)
                divisor = distance or 1.0
                features.append((dx / divisor, dy / divisor, distance / math.sqrt(2.0)))
        self.register_buffer("relative_features", torch.tensor(features, dtype=torch.float32))

    @staticmethod
    def _neighbors(x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        return F.unfold(x, kernel_size=3, padding=1).reshape(b, c, 9, h, w)

    def neighbor_attention(self, nodes: Tensor) -> Tensor:
        """Return normalized [B,9,Hg,Wg] edge weights, including the self edge."""
        _check_image(nodes, self.out_channels)
        query = self.query(nodes).unsqueeze(2)
        keys = self._neighbors(self.key(nodes))
        logits = (query * keys).sum(dim=1) / math.sqrt(self.out_channels)
        edge_bias = self.edge_compatibility(self.relative_features.to(nodes.dtype))
        logits = logits + edge_bias.reshape(1, 9, 1, 1)
        valid = self._neighbors(nodes.new_ones((1, 1, *nodes.shape[-2:])))[:, 0] > 0
        return logits.masked_fill(~valid, -torch.inf).softmax(dim=1)

    def aggregate_neighbors(self, nodes: Tensor, values: Tensor | None = None) -> Tensor:
        """Normalized local aggregation, exposed for boundary/constant checks."""
        values = nodes if values is None else values
        if values.shape != nodes.shape:
            raise ValueError("values and nodes must have identical shape.")
        attention = self.neighbor_attention(nodes)
        return (self._neighbors(values) * attention.unsqueeze(1)).sum(dim=2)

    def message_step(self, nodes: Tensor) -> Tensor:
        message = self.aggregate_neighbors(nodes, self.value(nodes))
        return nodes + self.update(F.silu(message)) / max(1, self.steps)

    def forward(self, x: Tensor) -> Tensor:
        _check_image(x, self.in_channels)
        base = self.input_proj(x)
        if self.steps == 0:
            return base
        initial = deterministic_adaptive_avg_pool2d(base, (self.grid_size, self.grid_size))
        nodes = initial
        for _ in range(self.steps):
            nodes = self.message_step(nodes)
        change = deterministic_bilinear_resize(nodes - initial, size=x.shape[-2:])
        return base + change


__all__ = [
    "DynamicSnakeConv2d", "DynamicSnakeBlock", "C4LiftingConv2d", "C4GroupConv2d",
    "C4EquivariantBlock", "SoftGridGraph", "bilinear_sample_border",
    "deterministic_bilinear_resize", "deterministic_adaptive_avg_pool2d",
]
