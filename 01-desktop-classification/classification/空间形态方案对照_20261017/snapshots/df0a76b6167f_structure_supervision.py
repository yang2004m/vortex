"""Isolated structural losses and a frozen, offline DINOv2 feature teacher.

``soft_cldice`` is the foreground soft-clDice LOSS (lower is better), using
the min/max-pooling soft skeleton of Shit et al., CVPR 2021. With trustworthy
foreground masks it is mask-based structural supervision. This experiment has
no human segmentation masks: ``ridge_target`` is a deterministic image-derived
pseudo target, so its use must be described as ridge self-supervision, never as
verified vortex topology. The loss makes no claim of a global connectivity
guarantee. Use BCE/Dice alongside it to constrain foreground volume/background.

Sources: https://github.com/jocpae/clDice (MIT; independent implementation),
https://github.com/facebookresearch/dinov2 (Apache-2.0; pinned official assets).
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY_SOURCE = ROOT.parent / "几何引导PPCAM_20261017" / "code" / "geometry_features.py"
GEOMETRY_SHA256 = "71eded3509a306fd6092e569377b1e3b30fc143ec41ca459bc4edd67c795a4c6"
LEGACY_NORMALIZATION = {"mean": [0.5], "std": [0.5]}
LEGACY_NORMALIZATION_SOURCE = ROOT.parent / "补充实验_任务1_2_4_5" / "code" / "training.py"
LEGACY_NORMALIZATION_SOURCE_SHA256 = "d4a845dc5bb7b8dc690f194f613ca0bdd4368c9b5836bb8cb50891169a6eeda8"
_geometry_module = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probability(value: Tensor, name: str) -> Tensor:
    if not isinstance(value, Tensor) or value.ndim != 4 or min(value.shape) < 1:
        raise ValueError(f"{name} must be a nonempty [B,C,H,W] tensor")
    if not value.is_floating_point():
        raise TypeError(f"{name} must contain floating probabilities, not labels/logits")
    if not torch.isfinite(value).all() or ((value < 0) | (value > 1)).any():
        raise ValueError(f"{name} must be finite probabilities in [0,1]")
    return value.float()


def _iterations(iterations: int) -> None:
    if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")


def _soft_erode(image: Tensor) -> Tensor:
    horizontal = -F.max_pool2d(-image, (1, 3), stride=1, padding=(0, 1))
    vertical = -F.max_pool2d(-image, (3, 1), stride=1, padding=(1, 0))
    return torch.minimum(horizontal, vertical)


def _soft_open(image: Tensor) -> Tensor:
    return F.max_pool2d(_soft_erode(image), 3, stride=1, padding=1)


def _soft_skeleton(image: Tensor, iterations: int) -> Tensor:
    skeleton = F.relu(image - _soft_open(image))
    for _ in range(iterations):
        image = _soft_erode(image)
        delta = F.relu(image - _soft_open(image))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


@torch.autocast(device_type="cuda", enabled=False)
@torch.autocast(device_type="cpu", enabled=False)
def soft_skeleton(image: Tensor, iterations: int = 10) -> Tensor:
    """Differentiable FP32 2-D soft skeleton; no binarization or hard thinning.

    Iterations limit the erosion depth, hence must be chosen for the expected
    structure thickness. Padding follows the reference min/max-pool operators.
    A spatially constant foreground has no extracted skeleton under this rule.
    """
    _iterations(iterations)
    return _soft_skeleton(_probability(image, "image"), iterations)


@torch.autocast(device_type="cuda", enabled=False)
@torch.autocast(device_type="cpu", enabled=False)
def soft_cldice(pred_probability: Tensor, target_probability: Tensor,
                iterations: int = 10, smooth: float = 1e-6) -> Tensor:
    """Return scalar foreground soft-clDice loss, averaged over valid samples.

    The target is detached. Tprec=overlap(S(pred),target)/mass(S(pred));
    Tsens=overlap(S(target),pred)/mass(S(target)); loss=1-harmonic_mean.
    Epsilon smooths these ratios. Reduction sums C,H,W within each sample.

    A sample whose target has no extracted skeleton is omitted: an empty
    background does not supply topology. If every sample is omitted, return
    graph-connected zero (including finite zero gradients). False foreground
    on empty targets must be handled by the companion BCE/Dice term. This
    convention also covers constant full targets with no extracted skeleton.
    """
    _iterations(iterations)
    if not isinstance(smooth, (int, float)) or not math.isfinite(smooth) or smooth <= 0:
        raise ValueError("smooth must be finite and positive")
    pred = _probability(pred_probability, "pred_probability")
    target = _probability(target_probability, "target_probability").detach()
    if pred.shape != target.shape or pred.device != target.device:
        raise ValueError("prediction and target must share shape and device")
    pred_skeleton = _soft_skeleton(pred, iterations)
    target_skeleton = _soft_skeleton(target, iterations)
    axes = (1, 2, 3)
    target_mass = target_skeleton.sum(axes)
    valid = target_mass > 0
    tprec = ((pred_skeleton * target).sum(axes) + smooth) / (pred_skeleton.sum(axes) + smooth)
    tsens = ((target_skeleton * pred).sum(axes) + smooth) / (target_mass + smooth)
    score = 2.0 * tprec * tsens / (tprec + tsens).clamp_min(smooth)
    loss = (1.0 - score).clamp(0.0, 1.0)
    # Multiplication plus denominator clamp avoids an undefined empty reduction.
    return (loss * valid.to(loss.dtype)).sum() / valid.sum().clamp_min(1)


@torch.no_grad()
def ridge_target(inputs: Tensor, size: int = 80) -> Tensor:
    """Detached FP32 [B,1,size,size] automatic ridge pseudo probabilities.

    Read-only import of the prior frozen geometry implementation, checked by
    SHA256. Original 440px full-resolution ridge response is bilinearly resized
    without per-image min/max rescaling or any class/box/mask input.
    """
    global _geometry_module
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("size must be a positive integer")
    if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (1, 440, 440):
        raise ValueError("inputs must have shape [B,1,440,440]")
    if _geometry_module is None:
        if _sha256(GEOMETRY_SOURCE) != GEOMETRY_SHA256:
            raise RuntimeError("Frozen geometry dependency hash changed")
        spec = importlib.util.spec_from_file_location("_morph_frozen_geometry", GEOMETRY_SOURCE)
        _geometry_module = importlib.util.module_from_spec(spec)
        # Execute inspected source directly so even callers without -B cannot
        # create a __pycache__ file in the read-only previous experiment.
        exec(compile(GEOMETRY_SOURCE.read_bytes(), str(GEOMETRY_SOURCE), "exec"),
             _geometry_module.__dict__)
    ridge = _geometry_module.compute_geometry(inputs, patch_size=22)["full"][:, 0:1]
    return F.interpolate(ridge, size=(size, size), mode="bilinear", align_corners=False).detach().float()


def _inside(root: Path, relative_path: str) -> Path:
    result = (root / relative_path).resolve()
    if root.resolve() not in result.parents:
        raise ValueError("Asset path must stay inside asset_root")
    return result


class FrozenDinoTeacher(nn.Module):
    """Lazy offline official DINOv2 ViT-S/14 dense feature extractor.

    Construction never imports model code, loads weights, downloads, or touches
    a default cache. ``forward`` consumes normalized grayscale [B,1,440,440]
    from the verified original mean=.5,std=.5 transform; it recovers [0,1],
    resizes the whole image to ``image_size`` (no crop, bilinear, antialias),
    repeats grayscale to RGB, then applies ImageNet mean/std. Default 280 gives
    20x20 p14 patches, aligned over the whole field of view. Output dense is
    final LayerNorm patch tokens (not CLS), detached FP32 [B,384,20,20].
    """
    model_name = "dinov2_vits14"
    dimension = 384
    patch_size = 14

    def __init__(self, asset_root: Path | str = ROOT / "assets", device=None, image_size: int = 280):
        super().__init__()
        if not isinstance(image_size, int) or isinstance(image_size, bool) or image_size < 14 or image_size % 14:
            raise ValueError("image_size must be a positive multiple of 14")
        self.asset_root = Path(asset_root).resolve()
        self.image_size = image_size
        self.register_buffer("_anchor", torch.empty(0, device=device), persistent=False)
        self.teacher = None
        self.asset_manifest = None
        self.eval()

    def train(self, mode: bool = True):
        # Frozen feature targets must not change with a parent module's .train().
        return super().train(False)

    def _load(self):
        if self.teacher is not None:
            return
        manifest = json.loads((self.asset_root / "teacher_asset_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("model_name") != self.model_name or manifest.get("dimension") != self.dimension:
            raise RuntimeError("Teacher manifest model does not match dinov2_vits14")
        for entry in manifest["files"]:
            path = _inside(self.asset_root, entry["path"])
            if not path.is_file() or _sha256(path) != entry["sha256"]:
                raise RuntimeError(f"Teacher asset SHA256 mismatch: {entry['path']}")
        source_root = _inside(self.asset_root, manifest["code_directory"])
        existing = sys.modules.get("dinov2")
        if existing is not None and source_root not in Path(existing.__file__).resolve().parents:
            raise RuntimeError("A different dinov2 source tree is already imported")
        sys.path.insert(0, str(source_root))
        try:
            vits = importlib.import_module("dinov2.models.vision_transformer")
        finally:
            sys.path.remove(str(source_root))
        # Exact official hub/backbones.py dinov2_vits14 architecture parameters.
        # Official constructors initialize random weights before loading. Keep
        # this lazy target creation from advancing the experiment's CPU RNG.
        with torch.random.fork_rng(devices=[]):
            model = vits.vit_small(img_size=518, patch_size=14, init_values=1.0,
                                   ffn_layer="mlp", block_chunks=0, num_register_tokens=0,
                                   interpolate_antialias=False, interpolate_offset=0.1)
        weights = _inside(self.asset_root, manifest["weights"])
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.requires_grad_(False)
        model.eval()
        self.teacher = model.to(device=self._anchor.device, dtype=torch.float32)
        self.asset_manifest = manifest

    @torch.no_grad()
    @torch.autocast(device_type="cuda", enabled=False)
    @torch.autocast(device_type="cpu", enabled=False)
    def forward(self, inputs: Tensor) -> Dict[str, Tensor]:
        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (1, 440, 440) or inputs.shape[0] < 1:
            raise ValueError("inputs must have shape [B,1,440,440]")
        if not inputs.is_floating_point() or not torch.isfinite(inputs).all():
            raise ValueError("inputs must be finite floating normalized grayscale")
        self._load()
        image = (inputs.detach().to(device=self._anchor.device, dtype=torch.float32) * 0.5 + 0.5).clamp(0, 1)
        image = F.interpolate(image, (self.image_size, self.image_size), mode="bilinear",
                              align_corners=False, antialias=True).expand(-1, 3, -1, -1)
        mean = image.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = image.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        # Prevent accidental external half()/train() calls from changing target semantics.
        self.teacher.float().eval()
        tokens = self.teacher.forward_features((image - mean) / std)["x_norm_patchtokens"]
        grid = self.image_size // self.patch_size
        dense = tokens.transpose(1, 2).reshape(inputs.shape[0], self.dimension, grid, grid)
        return {"dense": dense.detach().float().contiguous()}
