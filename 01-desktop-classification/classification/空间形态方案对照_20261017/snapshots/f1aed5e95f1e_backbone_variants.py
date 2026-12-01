"""Classification backbones for the requested structural ablation.

All modules and initialization come from the local p2/Block2 implementation.
These are *not* standard ViT blocks: the legacy outer residual adds the block
input a second time.  Spatial-only and channel-only remove one attention
branch while preserving that outer residual and the MLP residual.

``parallel_spatial_channel`` retains every module, residual, and MLP position.
Only the channel branch input changes: it reads normalized original patch
tokens instead of the spatially updated patch tokens. This tests the serial
spatial-to-channel dependency, not every possible alternating architecture.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("spatial_only", "channel_only", "spatial_channel", "parallel_spatial_channel")
DISPLAY_NAMES = {
    "spatial_only": "Spatial-only under legacy Block2 residuals",
    "channel_only": "Channel-only under legacy Block2 residuals",
    "spatial_channel": "Spatial + Channel in each Block2",
    "parallel_spatial_channel": "Parallel Spatial and Channel within each Block2",
}
GEOMETRY = dict(image_size=440, patch_size=22, in_channels=1, embed_dim=512,
                depth=8, heads=8, mlp_ratio=4, num_classes=2, pretrained=False)


def build_source_model():
    """Load source modules locally; pretraining and downloads are disabled."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from VIT.models.Deit import deit_p2_base_patch16_224
    return deit_p2_base_patch16_224(pretrained=False, num_classes=2)


def clone_state(state):
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def state_sha256(state):
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def build_canonical_state(seed=26):
    """One source initialization per seed shared exactly by all four arms."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        source = build_source_model()
    return clone_state(source.state_dict())


class AblationBlock(nn.Module):
    def __init__(self, source, variant):
        super().__init__()
        self.variant = variant
        self.drop_path = source.drop_path
        self.norm2, self.mlp = source.norm2, source.mlp
        if variant != "channel_only":
            self.norm1, self.attn = source.norm1, source.attn
        if variant != "spatial_only":
            self.norm3, self.attn_chan = source.norm3, source.attn_chan

    def spatial_residual(self, x):
        return x + self.attn(self.norm1(x))[0]

    def channel_residual(self, x, channel_input=None):
        cls, patches = x[:, :1], x[:, 1:]
        channel_patches = patches if channel_input is None else channel_input[:, 1:]
        updated = patches + self.attn_chan(self.norm3(channel_patches))[0]
        return torch.cat((cls, updated), dim=1)

    def outer_and_mlp(self, block_input, attention_result):
        # Preserve the original two-level residual; do not simplify to x+S+C.
        x = block_input + self.drop_path(attention_result)
        return x + self.drop_path(self.mlp(self.norm2(x)))

    def forward(self, x):
        block_input = x
        if self.variant != "channel_only":
            x = self.spatial_residual(x)
        if self.variant != "spatial_only":
            x = self.channel_residual(x, block_input if self.variant == "parallel_spatial_channel" else None)
        return self.outer_and_mlp(block_input, x)


class SupplementBackbone(nn.Module):
    """Logits-first model with unchanged patch convolution and average head."""
    def __init__(self, source, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant}; choose {VARIANTS}")
        self.variant = variant
        self.display_name = DISPLAY_NAMES[variant]
        self.num_classes = source.num_classes
        self.num_features = self.embed_dim = source.embed_dim
        self.patch_embed = source.patch_embed
        self.cls_token, self.pos_embed = source.cls_token, source.pos_embed
        self.pos_drop = source.pos_drop
        self.blocks = nn.ModuleList([AblationBlock(block, variant) for block in source.blocks])
        self.norm, self.head, self.avgpool = source.norm, source.head, source.avgpool
        self.gradient_checkpointing = False

    def _apply_block(self, function, x):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(function, x, use_reentrant=False)
        return function(x)

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        if x.shape[1] != self.pos_embed.shape[1]:
            raise ValueError("Expected 440x440 input with 22x22 patches")
        x = self.pos_drop(x + self.pos_embed)
        for block in self.blocks:
            x = self._apply_block(block, x)
        x = self.norm(x)
        return x[:, 0], x[:, 1:]

    def forward(self, x, return_features=False):
        cls, patches = self.forward_features(x)
        b, n, c = patches.shape
        side = int(n ** 0.5)
        if side * side != n:
            raise ValueError("Patch grid must be square")
        grid = patches.reshape(b, side, side, c).permute(0, 3, 1, 2).contiguous()
        saf_all = self.head(grid)
        logits = self.avgpool(saf_all).flatten(1)
        return (logits, cls, patches, saf_all) if return_features else logits

    def forward_logits(self, x):
        return self.forward(x)


def build_variant(variant, seed=26, canonical_state=None):
    """Create and strictly load only the active subset of canonical tensors."""
    if canonical_state is None:
        canonical_state = build_canonical_state(seed)
    source = build_source_model()
    model = SupplementBackbone(source, variant)
    keys = set(model.state_dict())
    missing = keys - set(canonical_state)
    if missing:
        raise RuntimeError(f"Canonical state missing keys: {sorted(missing)}")
    state = {key: canonical_state[key] for key in keys}
    model.load_state_dict(state, strict=True)
    return model


def load_variant_checkpoint(path, device="cpu"):
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    variant = payload.get("variant", payload.get("config", {}).get("variant"))
    if variant not in VARIANTS:
        raise ValueError("Checkpoint has no recognized supplement variant")
    model = SupplementBackbone(build_source_model(), variant)
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval(), payload


def parameter_report(model):
    return {"variant": model.variant, "display_name": model.display_name,
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "state_keys": len(model.state_dict()), "geometry": GEOMETRY,
            "standard_vit": False,
            "schedule": "(S?,C?,outer,MLP) repeated 8 times",
            "channel_input": ("original patch tokens" if model.variant == "parallel_spatial_channel"
                              else "spatially updated patch tokens" if model.variant == "spatial_channel"
                              else "original patch tokens" if model.variant == "channel_only" else "disabled")}
