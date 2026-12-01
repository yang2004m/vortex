"""Frozen DINOv2 features and a small, spatially supervised detector.

Inputs are RGB float images in [0, 1], exactly 224 x 224.  All dense heads
have a 56 x 56 grid.  Tangents use the unoriented double-angle convention
(cos(2 theta), sin(2 theta)).  A predicted box centre is not a physical vortex
centre.  No downloads or per-image score normalization happen in this module.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F


EXPECTED_WEIGHT_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _asset_path(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Asset path escapes asset root: {name}")
    return path


def _load_dino(asset_root: Path, pretrained: bool) -> tuple[nn.Module, dict]:
    root = asset_root.resolve()
    manifest = json.loads((root / "teacher_asset_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("model_name") != "dinov2_vits14" or manifest.get("dimension") != 384:
        raise ValueError("Expected the pinned official DINOv2 ViT-S/14 asset manifest")
    # Source verification applies even in explicitly unpretrained smoke tests.
    for entry in manifest["files"]:
        path = _asset_path(root, entry["path"])
        if not path.is_file() or _sha256(path) != entry["sha256"]:
            raise RuntimeError(f"DINO asset SHA256 mismatch: {entry['path']}")
    weights = _asset_path(root, manifest["weights"])
    if _sha256(weights) != EXPECTED_WEIGHT_SHA256:
        raise RuntimeError("DINOv2 checkpoint does not match the approved public checkpoint")
    source_root = _asset_path(root, manifest["code_directory"])
    existing = sys.modules.get("dinov2")
    if existing is not None and source_root not in Path(existing.__file__).resolve().parents:
        raise RuntimeError("Another DINOv2 source tree is already imported in this process")
    sys.path.insert(0, str(source_root))
    try:
        official = importlib.import_module("dinov2.models.vision_transformer")
    finally:
        sys.path.remove(str(source_root))
    # The official pretrained checkpoint has a 518-pixel positional grid.
    # Runtime interpolation supplies the 16 x 16 grid for 224-pixel inputs.
    # Encoder construction must not advance the trainable decoder's RNG.
    with torch.random.fork_rng(devices=[]):
        encoder = official.vit_small(
            img_size=518, patch_size=14, init_values=1.0, ffn_layer="mlp",
            block_chunks=0, num_register_tokens=0,
            interpolate_antialias=False, interpolate_offset=0.1,
        )
    if pretrained:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        encoder.load_state_dict(state, strict=True)
    encoder.requires_grad_(False).eval()
    return encoder, manifest


def _conv(in_channels: int, out_channels: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(8, out_channels), nn.SiLU(inplace=True),
    )


def _head(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(_conv(in_channels, 32), nn.Conv2d(32, out_channels, 1))


class GeometryDetector(nn.Module):
    """All experimental arms use this identical architecture.

    DINOv2 always remains frozen.  Reconstruction adapts the small detail and
    decoder branches, not the public DINO encoder.  Geometric supervision is
    selected by the loss, rather than by replacing the architecture.
    """
    image_size = 224
    output_size = 56
    output_stride = 4

    def __init__(self, asset_root: Path, pretrained: bool = True):
        super().__init__()
        self.encoder, self.asset_manifest = _load_dino(Path(asset_root), pretrained)
        self.encoder_pretrained = bool(pretrained)
        self.register_buffer("imagenet_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.detail112 = _conv(3, 16, stride=2)
        self.detail56 = _conv(16, 32, stride=2)
        self.detail28 = _conv(32, 64, stride=2)
        self.dino_adapter = nn.Sequential(nn.Conv2d(384, 96, 1), nn.GroupNorm(8, 96), nn.SiLU())
        self.decode28 = nn.Sequential(_conv(160, 96), _conv(96, 96))
        self.decode56 = nn.Sequential(_conv(128, 64), _conv(64, 64))
        self.curve_head = _head(64, 1)
        self.tangent_head = _head(64, 2)
        self.geometry_adapter = _conv(3, 16)
        self.detection_fusion = nn.Sequential(_conv(80, 64), _conv(64, 64))
        self.center_head = _head(64, 1)
        self.wh_head = _head(64, 2)
        self.offset_head = _head(64, 2)
        self.reconstruction_head = _head(64, 1)
        # Stable sparse-centre initialization, with a moderate 32-pixel box.
        for head in (self.curve_head, self.tangent_head, self.center_head,
                     self.wh_head, self.offset_head, self.reconstruction_head):
            nn.init.normal_(head[-1].weight, std=.001)
            nn.init.zeros_(head[-1].bias)
        nn.init.constant_(self.center_head[-1].bias, math.log(.1 / .9))
        nn.init.constant_(self.curve_head[-1].bias, -2.)
        with torch.no_grad():
            self.tangent_head[-1].bias.copy_(torch.tensor([1., 0.]))
        nn.init.constant_(self.wh_head[-1].bias, math.log(math.expm1(8.)))

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, images: Tensor) -> dict[str, Tensor]:
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, 224, 224) or images.shape[0] < 1:
            raise ValueError("Expected nonempty RGB images [B, 3, 224, 224]")
        if not images.is_floating_point() or not torch.isfinite(images).all():
            raise ValueError("Images must contain finite floats in [0, 1]")
        if images.detach().amin() < 0 or images.detach().amax() > 1:
            raise ValueError("Images must lie in [0, 1], before ImageNet normalization")
        # no_grad, eval, and disabled autocast jointly define the frozen encoder.
        with torch.no_grad(), torch.autocast(device_type=images.device.type, enabled=False):
            self.encoder.float().eval()
            normalized = (images.float() - self.imagenet_mean.float()) / self.imagenet_std.float()
            tokens = self.encoder.forward_features(normalized)["x_norm_patchtokens"]
            dense = tokens.transpose(1, 2).reshape(images.shape[0], 384, 16, 16).contiguous()
        f112 = self.detail112(images)
        f56 = self.detail56(f112)
        f28 = self.detail28(f56)
        semantic = F.interpolate(self.dino_adapter(dense), size=(28, 28), mode="bilinear", align_corners=False)
        decoded28 = self.decode28(torch.cat((semantic, f28), dim=1))
        decoded = self.decode56(torch.cat((
            F.interpolate(decoded28, size=(56, 56), mode="bilinear", align_corners=False), f56), dim=1))
        curve_logits = self.curve_head(decoded)
        tangent = F.normalize(self.tangent_head(decoded), p=2, dim=1, eps=1e-6)
        curve_probability = curve_logits.sigmoid()
        # Detection can learn to use or suppress predicted geometry.  Targets
        # are never fed into this path, including during supervised training.
        geometry = self.geometry_adapter(torch.cat((curve_probability, tangent * curve_probability), dim=1))
        detection = self.detection_fusion(torch.cat((decoded, geometry), dim=1))
        return {
            "center_logits": self.center_head(detection),
            "wh": F.softplus(self.wh_head(detection)) * self.output_stride,
            "offset": self.offset_head(detection).sigmoid(),
            "curve_logits": curve_logits,
            "tangent": tangent,
            "reconstruction": self.reconstruction_head(decoded).sigmoid(),
        }


def _iou_one_many(box: Tensor, others: Tensor) -> Tensor:
    lo = torch.maximum(box[:2], others[:, :2])
    hi = torch.minimum(box[2:], others[:, 2:])
    intersection = (hi - lo).clamp_min(0).prod(dim=1)
    area_a = (box[2:] - box[:2]).clamp_min(0).prod()
    area_b = (others[:, 2:] - others[:, :2]).clamp_min(0).prod(dim=1)
    return intersection / (area_a + area_b - intersection).clamp_min(1e-12)


@torch.no_grad()
def decode_detections(outputs: dict[str, Tensor], size: int = 224,
                      score_threshold: float = .3, topk: int = 10,
                      nms_iou: float = .3) -> list[list[dict[str, float]]]:
    """Absolute sigmoid confidence, 3 x 3 peaks, fixed threshold and box NMS.

    Coordinates are continuous xyxy in the requested square image size.  The
    model's wh is always expressed in native 224-input pixels and is rescaled.
    Zero predictions is an ordinary possible result.  No per-image min/max.
    """
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("size must be a positive integer")
    if not isinstance(topk, int) or isinstance(topk, bool) or topk < 1:
        raise ValueError("topk must be a positive integer")
    if not 0 <= score_threshold <= 1 or not 0 <= nms_iou <= 1:
        raise ValueError("score_threshold and nms_iou must lie in [0, 1]")
    logits, wh, offsets = (outputs[k].detach().float() for k in ("center_logits", "wh", "offset"))
    if logits.ndim != 4 or logits.shape[1:] != (1, 56, 56):
        raise ValueError("Expected center_logits [B,1,56,56]")
    if wh.shape != (logits.shape[0], 2, 56, 56) or offsets.shape != wh.shape:
        raise ValueError("Expected wh and offset [B,2,56,56]")
    if not all(torch.isfinite(x).all() for x in (logits, wh, offsets)):
        raise ValueError("Cannot decode nonfinite predictions")
    if (wh < 0).any() or (offsets < 0).any() or (offsets > 1).any():
        raise ValueError("wh must be nonnegative and offset must lie in [0,1]")
    probability = logits.sigmoid()
    peaks = probability.eq(F.max_pool2d(probability, 3, stride=1, padding=1))
    result: list[list[dict[str, float]]] = []
    for image_index in range(logits.shape[0]):
        scores = probability[image_index, 0].flatten()
        active = (peaks[image_index, 0].flatten() & (scores >= score_threshold)).nonzero().flatten()
        if active.numel() == 0:
            result.append([])
            continue
        ordered = active[torch.argsort(scores[active], descending=True, stable=True)[:topk]]
        yy, xx = torch.div(ordered, 56, rounding_mode="floor"), ordered % 56
        offsets_at = offsets[image_index, :, yy, xx].T
        centers = (torch.stack((xx, yy), dim=1).float() + offsets_at) * 4.
        sizes = wh[image_index, :, yy, xx].T
        boxes = torch.cat((centers - sizes / 2., centers + sizes / 2.), dim=1)
        boxes = (boxes * (size / 224.)).clamp(0., float(size))
        kept: list[int] = []
        for candidate in range(len(ordered)):
            if not (boxes[candidate, 2:] > boxes[candidate, :2]).all():
                continue
            if kept and (_iou_one_many(boxes[candidate], boxes[kept]) > nms_iou).any():
                continue
            kept.append(candidate)
        result.append([
            dict(x1=float(boxes[i, 0]), y1=float(boxes[i, 1]), x2=float(boxes[i, 2]),
                 y2=float(boxes[i, 3]), score=float(scores[ordered[i]])) for i in kept
        ])
    return result
