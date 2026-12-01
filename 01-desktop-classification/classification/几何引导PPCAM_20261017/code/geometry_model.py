"""Geometry-guided PPCAM, isolated from the immutable original implementation.

The common parameters keep their original names and serial Block2 residuals.
Geometry describes *all* visible arcs; it is not a vortex pseudo mask. Only
the image-label classification objective makes the head vortex-specific.

``geometry_strength`` is an additive attention-logit coefficient in [0, .5].
The input adapter is scaled by ``geometry_strength / .5``. The baseline arm
executes the same architecture with both coefficients zero and no aux loss.
The geometry arm starts at strength zero; a caller may warm it to .5.

Auxiliary weights: ridge 1, direction .5, bend .5, connection .25,
coherence .25. ``geom_loss()['total']`` does NOT include the external .1
auxiliary multiplier, which belongs to the recorded training configuration.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from geometry_features import build_connection_bias, compute_geometry

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OLD_CODE = PROJECT_ROOT / "补充实验_任务1_2_4_5" / "code"
SOURCE_CHECKPOINT = Path(r"D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt")
SOURCE_SHA256 = "4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e"
MAP_ORDER = ("M0_SAF_only", "M1_SA_x_SAF", "M2_PSA_only", "M3_PSA_x_SAF")
FORMAT_VERSION = "geometry_ppcam_v1"
AUX_WEIGHTS = {"ridge": 1.0, "direction": .5, "bend": .5,
               "connect": .25, "coherence": .25}


def _source_module():
    name = "_geometry_frozen_backbone_variants"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, OLD_CODE / "backbone_variants.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class GeometryAttention(nn.Module):
    """Original spatial attention with a finite, soft patch-pair prior."""
    def __init__(self, source):
        super().__init__()
        self.vis, self.num_heads, self.scale = source.vis, source.num_heads, source.scale
        self.qkv, self.attn_drop = source.qkv, source.attn_drop
        self.proj, self.proj_drop = source.proj, source.proj_drop

    def forward(self, x, bias, strength):
        batch, count, channels = x.shape
        qkv = self.qkv(x).reshape(batch, count, 3, self.num_heads,
                                  channels // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (q @ k.transpose(-2, -1)) * self.scale
        # Preserve the exact original autocast path when disabled. Adding an
        # FP32 zero bias would otherwise silently promote half/bfloat scores.
        if strength:
            scores = scores + (strength * bias).to(dtype=scores.dtype)
        weights = scores.softmax(dim=-1)
        value = (self.attn_drop(weights) @ v).transpose(1, 2).reshape(batch, count, channels)
        value = self.proj_drop(self.proj(value))
        return value, weights, q, k, self.scale


class GeometryBlock(nn.Module):
    """Keep S -> C(spatially updated patches) -> outer residual -> MLP."""
    def __init__(self, source):
        super().__init__()
        self.norm1, self.attn = source.norm1, GeometryAttention(source.attn)
        self.norm2, self.norm3 = source.norm2, source.norm3
        self.attn_chan, self.drop_path, self.mlp = source.attn_chan, source.drop_path, source.mlp

    def forward(self, x, bias, strength, return_maps=False):
        original = x
        spatial, weights, q, k, scale = self.attn(self.norm1(x), bias, strength)
        x1 = x + spatial
        cls, patches = x1[:, :1], x1[:, 1:]
        channel, channel_weights = self.attn_chan(self.norm3(patches))
        x2 = torch.cat((cls, patches + channel), dim=1)
        x = original + self.drop_path(x2)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        if not return_maps:
            return x
        # PSAM uses the original q@channelWeight and k@channelWeight algebra.
        # Full matmul here preserves the original numerical path in FP32. The
        # same finite bias is added; the CLS row is zero by construction.
        q2, k2 = q @ channel_weights, k @ channel_weights
        psa_scores = (q2 @ k2.transpose(-2, -1)) * scale
        if strength:
            psa_scores = psa_scores + (strength * bias).to(dtype=psa_scores.dtype)
        psa = psa_scores.softmax(dim=-1)
        return x, weights.mean(dim=1)[:, 0, 1:], psa.mean(dim=1)[:, 0, 1:]


class GeometryPPCAM(nn.Module):
    def __init__(self, source, arm="geometry", seed=2026):
        super().__init__()
        if arm not in {"baseline", "geometry"}:
            raise ValueError("arm must be baseline or geometry")
        self.arm, self.seed = arm, int(seed)
        self.variant = "spatial_channel"
        self.num_classes = source.num_classes
        self.num_features = self.embed_dim = source.embed_dim
        self.patch_embed = source.patch_embed
        self.cls_token, self.pos_embed, self.pos_drop = source.cls_token, source.pos_embed, source.pos_drop
        self.blocks = nn.ModuleList([GeometryBlock(block) for block in source.blocks])
        self.norm, self.head, self.avgpool = source.norm, source.head, source.avgpool
        self.geometry_input = nn.Conv2d(5, self.embed_dim, 1, bias=True)
        self.geometry_head = nn.Conv2d(self.embed_dim, 5, 1, bias=True)
        nn.init.zeros_(self.geometry_input.weight)
        nn.init.zeros_(self.geometry_input.bias)
        nn.init.normal_(self.geometry_head.weight, mean=0., std=.01)
        nn.init.zeros_(self.geometry_head.bias)
        self.max_strength = .5
        self.geometry_strength = 0.
        self.gradient_checkpointing = False
        self.source_checkpoint_sha256 = None

    def set_geometry_strength(self, strength):
        value = float(strength)
        if not math.isfinite(value) or not 0 <= value <= self.max_strength:
            raise ValueError("geometry strength must be finite in [0, .5]")
        self.geometry_strength = value
        return self

    @property
    def effective_strength(self):
        return self.geometry_strength if self.arm == "geometry" else 0.

    def forward_bundle(self, inputs, return_maps=False):
        if inputs.ndim != 4 or inputs.shape[1:] != (1, 440, 440):
            raise ValueError("Expected normalized grayscale [B,1,440,440]")
        with torch.no_grad():
            geometry = compute_geometry(inputs.detach(), patch_size=22)
            target = geometry["grid"].detach()
            bias = build_connection_bias(target, include_cls=True, radius=2.5).detach()
        if target.shape[1:] != (5, 20, 20) or bias.shape[1:] != (1, 401, 401):
            raise ValueError("Geometry contract mismatch")
        # Adapter and prediction head execute in both arms. A zero coefficient
        # disables the baseline injection, even after shared initialization.
        patches = self.patch_embed(inputs)
        injection = self.geometry_input(target).flatten(2).transpose(1, 2)
        patches = patches + (self.effective_strength / self.max_strength) * injection
        x = torch.cat((self.cls_token.expand(inputs.shape[0], -1, -1), patches), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        sa_layers, psa_layers = [], []
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and not return_maps:
                from torch.utils.checkpoint import checkpoint
                # Bind block now, rather than capturing the loop's final block
                # for backward-time recomputation.
                def run(value, current=block):
                    return current(value, bias, self.effective_strength, False)
                x = checkpoint(run, x, use_reentrant=False)
            elif return_maps:
                x, sa, psa = block(x, bias, self.effective_strength, True)
                sa_layers.append(sa)
                psa_layers.append(psa)
            else:
                x = block(x, bias, self.effective_strength, False)
        x = self.norm(x)
        grid = x[:, 1:].reshape(inputs.shape[0], 20, 20, self.embed_dim).permute(0, 3, 1, 2).contiguous()
        saf_all = self.head(grid)
        logits = self.avgpool(saf_all).flatten(1)
        prediction = self.geometry_head(grid)
        bundle = {"logits": logits, "geometry_pred": prediction, "geometry_targets": target,
                  "geometry_full": geometry["full"].detach(), "connection_bias": bias,
                  "saf_all": saf_all, "geometry_strength": self.effective_strength}
        if return_maps:
            sa = torch.stack(sa_layers).sum(0).reshape(inputs.shape[0], 1, 20, 20)
            psa = torch.stack(psa_layers).sum(0).reshape(inputs.shape[0], 1, 20, 20)
            saf = saf_all[:, 1:2]  # Fixed vortex class; never selected from GT.
            native = dict(zip(MAP_ORDER, (F.relu(saf), F.relu(sa * saf), F.relu(psa), F.relu(psa * saf))))
            bundle.update({"sa": sa, "psa": psa, "maps_native": native,
                           "maps": {key: F.interpolate(value, size=inputs.shape[-2:], mode="bilinear",
                                                         align_corners=False) for key, value in native.items()},
                           "pred_cls": logits.argmax(1),
                           "selected_class": torch.ones(inputs.shape[0], dtype=torch.long, device=inputs.device)})
        return bundle

    def forward_logits(self, inputs):
        return self.forward_bundle(inputs, return_maps=False)["logits"]

    def forward(self, inputs):
        return self.forward_logits(inputs)

    def geom_loss(self, bundle):
        # Loss reductions and small confidence denominators always use FP32,
        # including when the caller's training loop has autocast enabled.
        with torch.autocast(device_type=bundle["geometry_pred"].device.type, enabled=False):
            return self._geom_loss_fp32(bundle)

    def _geom_loss_fp32(self, bundle):
        prediction = bundle["geometry_pred"].float()
        target = bundle["geometry_targets"].detach().float()
        if self.arm == "baseline":
            zero = prediction.sum() * 0.
            return {key: zero for key in ("total", *AUX_WEIGHTS)}
        ridge = target[:, :1].clamp(0, 1)
        unit_target = target[:, 1:3] / ridge.clamp_min(.05)
        coherence = (target[:, 3:4] / ridge.clamp_min(.05)).clamp(0, 1)
        bend_target = (target[:, 4:5] / ridge.clamp_min(.05)).clamp(0, 1)
        confidence = (ridge * coherence).detach()

        def weighted_mean(value, weight):
            return (value * weight).sum() / weight.expand_as(value).sum().clamp_min(1.)

        direction = prediction[:, 1:3].tanh()
        losses = {
            "ridge": F.binary_cross_entropy_with_logits(prediction[:, :1], ridge),
            "direction": weighted_mean(F.smooth_l1_loss(direction, unit_target, reduction="none"), confidence),
            "coherence": weighted_mean(F.binary_cross_entropy_with_logits(prediction[:, 3:4], coherence,
                                                                           reduction="none"), ridge),
            "bend": weighted_mean(F.smooth_l1_loss(prediction[:, 4:5].sigmoid(), bend_target,
                                                  reduction="none"), confidence),
        }
        # Preserve observed neighbor relations, not an indiscriminate demand
        # that every adjacent arc point in the same direction. Crossing or
        # changing directions can remain different when targets say so.
        direction_unit = F.normalize(direction, dim=1, eps=.1)
        target_unit = F.normalize(unit_target, dim=1, eps=.1)
        connection_terms = []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            height, width = direction.shape[-2:]
            ay = slice(max(0, -dy), min(height, height - dy))
            ax = slice(max(0, -dx), min(width, width - dx))
            by = slice(max(0, dy), min(height, height + dy))
            bx = slice(max(0, dx), min(width, width + dx))
            relation = (direction_unit[:, :, ay, ax] * direction_unit[:, :, by, bx]).sum(1, keepdim=True)
            truth = (target_unit[:, :, ay, ax] * target_unit[:, :, by, bx]).sum(1, keepdim=True)
            weight = confidence[:, :, ay, ax] * confidence[:, :, by, bx]
            connection_terms.append(weighted_mean(F.smooth_l1_loss(relation, truth, reduction="none"), weight))
        losses["connect"] = torch.stack(connection_terms).mean()
        losses["total"] = sum(AUX_WEIGHTS[key] * losses[key] for key in AUX_WEIGHTS)
        return losses


def build_model(checkpoint=None, arm="geometry", seed=2026, device="cpu"):
    """Build a paired initialization; load an old source with exact key checks.

    If ``checkpoint`` is a geometry checkpoint, use ``load_checkpoint`` to
    restore its recorded arm and strength. ``None`` gives source random init.
    Caller RNG states are preserved, including the new module initialization.
    """
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        source = _source_module().build_source_model()
        if checkpoint is not None:
            path = Path(checkpoint).resolve()
            digest = sha256_file(path)
            if path == SOURCE_CHECKPOINT.resolve() and digest != SOURCE_SHA256:
                raise ValueError("Frozen source checkpoint SHA256 mismatch")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(payload, dict) or "model" not in payload:
                raise ValueError("Source checkpoint must contain model")
            source.load_state_dict(payload["model"], strict=True)
        model = GeometryPPCAM(source, arm=arm, seed=seed)
        model.source_checkpoint_sha256 = digest if checkpoint is not None else None
    return model.to(device)


def load_checkpoint(path, device="cpu"):
    """Strictly restore the complete augmented architecture and arm metadata."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError("Geometry checkpoint must contain model state")
    config = payload.get("config", {})
    arm = payload.get("arm", config.get("arm"))
    if arm not in {"baseline", "geometry"}:
        raise ValueError("Geometry checkpoint has no recognized arm")
    seed = int(payload.get("seed", config.get("seed", 2026)))
    model = build_model(arm=arm, seed=seed, device="cpu")
    model.load_state_dict(payload["model"], strict=True)
    strength = payload.get("geometry_strength", payload.get("metadata", {}).get("geometry_strength"))
    if strength is None:
        raise ValueError("Geometry checkpoint must record geometry_strength")
    model.set_geometry_strength(strength)
    model.source_checkpoint_sha256 = payload.get("source_checkpoint_sha256", config.get("source_checkpoint_sha256"))
    return model.to(device).eval(), payload
