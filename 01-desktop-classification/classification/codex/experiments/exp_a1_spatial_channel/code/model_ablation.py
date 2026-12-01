"""Independent classification-only wrappers for the EXP-A1 ablation.

The A0 arm is deliberately *not* a standard ViT block.  It preserves the
current Block2 residual topology and removes only Block2's channel branch.
"""

from __future__ import print_function

import copy
import hashlib
import re
import sys
from pathlib import Path

from runtime_bootstrap import bootstrap_windows_conda_dlls

DLL_BOOTSTRAP = bootstrap_windows_conda_dlls()

import torch
import torch.nn as nn


CODE_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = CODE_DIR.parent
PROJECT_ROOT = EXPERIMENT_ROOT.parents[2]

A0_ARM = "channel_disabled_block2"
A1_ARM = "spatial_channel"
A0_DISPLAY_NAME = (
    "Channel-disabled Block2 (Spatial-only under the Block2 topology)"
)
A1_DISPLAY_NAME = "Spatial+Channel Block2"
EXPECTED_A0_PARAMETERS = 25683458
EXPECTED_A1_PARAMETERS = 34096642
EXPECTED_A0_KEYS = 104
EXPECTED_A1_KEYS = 152
EXPECTED_CHANNEL_KEYS = 48

CHANNEL_KEY_PATTERN = re.compile(
    r"^blocks\.([0-7])\.(norm3|attn_chan)\."
)


def add_project_to_path():
    value = str(PROJECT_ROOT)
    if value not in sys.path:
        sys.path.insert(0, value)


def build_original_p2():
    """Create the current source model with no pretraining or checkpoint."""
    add_project_to_path()
    from VIT.models.Deit import deit_p2_base_patch16_224

    return deit_p2_base_patch16_224(pretrained=False, num_classes=2)


class ClassificationBlock2(nn.Module):
    """Block2 classification path with an explicit channel enable switch."""

    def __init__(self, source_block, enable_channel_attention):
        super(ClassificationBlock2, self).__init__()
        self.enable_channel_attention = bool(enable_channel_attention)
        self.norm1 = source_block.norm1
        self.attn = source_block.attn
        self.drop_path = source_block.drop_path
        self.norm2 = source_block.norm2
        self.mlp = source_block.mlp
        if self.enable_channel_attention:
            self.norm3 = source_block.norm3
            self.attn_chan = source_block.attn_chan

    def forward(self, x):
        original_x = x
        spatial_output = self.attn(self.norm1(x))[0]
        x1 = x + spatial_output

        if self.enable_channel_attention:
            cls_token = x1[:, 0:1, :]
            patch_tokens = x1[:, 1:, :]
            channel_output = self.attn_chan(self.norm3(patch_tokens))[0]
            x2 = torch.cat((cls_token, patch_tokens + channel_output), dim=1)
        else:
            # This deliberately preserves Block2's second residual topology.
            x2 = x1

        x = original_x + self.drop_path(x2)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class P2ClassificationAblation(nn.Module):
    """Logits-only p2 model preserving the current patch-head classifier."""

    def __init__(self, source_model, enable_channel_attention):
        super(P2ClassificationAblation, self).__init__()
        self.enable_channel_attention = bool(enable_channel_attention)
        self.num_classes = int(source_model.num_classes)
        self.num_features = int(source_model.num_features)
        self.embed_dim = int(source_model.embed_dim)
        self.patch_embed = source_model.patch_embed
        self.cls_token = source_model.cls_token
        self.pos_embed = source_model.pos_embed
        self.pos_drop = source_model.pos_drop
        self.blocks = nn.ModuleList(
            [
                ClassificationBlock2(block, self.enable_channel_attention)
                for block in source_model.blocks
            ]
        )
        self.norm = source_model.norm
        self.head = source_model.head
        self.avgpool = source_model.avgpool

    @property
    def arm(self):
        return A1_ARM if self.enable_channel_attention else A0_ARM

    @property
    def display_name(self):
        return A1_DISPLAY_NAME if self.enable_channel_attention else A0_DISPLAY_NAME

    def forward_features(self, x):
        batch = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(batch, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, 0], x[:, 1:]

    def forward(self, x, return_patch_features=False):
        cls_token, patch_tokens = self.forward_features(x)
        batch, patch_count, channels = patch_tokens.shape
        grid = int(patch_count ** 0.5)
        if grid * grid != patch_count:
            raise RuntimeError("Patch count is not square: {}".format(patch_count))
        patch_grid = (
            patch_tokens.reshape(batch, grid, grid, channels)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        saf_all = self.head(patch_grid)
        logits = self.avgpool(saf_all).flatten(1)
        if return_patch_features:
            return logits, cls_token, patch_tokens, saf_all
        return logits


def wrap_source_model(source_model, arm):
    if arm not in (A0_ARM, A1_ARM):
        raise ValueError("Unknown arm: {}".format(arm))
    return P2ClassificationAblation(
        source_model, enable_channel_attention=(arm == A1_ARM)
    )


def clone_state_dict(state_dict):
    """Return an immutable-by-convention CPU clone, never live tensor views."""
    return {
        key: value.detach().to("cpu").clone()
        for key, value in state_dict.items()
    }


def channel_specific_keys(state_dict):
    return sorted([key for key in state_dict if CHANNEL_KEY_PATTERN.match(key)])


def filter_channel_state(state_dict):
    """Copy canonical state while removing exactly the 48 allowed keys."""
    channel_keys = channel_specific_keys(state_dict)
    if len(channel_keys) != EXPECTED_CHANNEL_KEYS:
        raise RuntimeError(
            "Expected {} channel keys, found {}".format(
                EXPECTED_CHANNEL_KEYS, len(channel_keys)
            )
        )
    return {
        key: value.detach().to("cpu").clone()
        for key, value in state_dict.items()
        if key not in set(channel_keys)
    }


def build_canonical_state(seed):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    original = build_original_p2()
    state = clone_state_dict(original.state_dict())
    del original
    if len(state) != EXPECTED_A1_KEYS:
        raise RuntimeError(
            "Canonical key count {}, expected {}".format(
                len(state), EXPECTED_A1_KEYS
            )
        )
    if len(channel_specific_keys(state)) != EXPECTED_CHANNEL_KEYS:
        raise RuntimeError("Canonical channel key whitelist mismatch")
    return state


def build_arm_from_canonical(arm, canonical_state):
    # Model construction RNG is irrelevant after strict canonical loading, but
    # the factory remains the sole source of the accepted module geometry.
    source = build_original_p2()
    model = wrap_source_model(source, arm)
    state = (
        filter_channel_state(canonical_state)
        if arm == A0_ARM
        else clone_state_dict(canonical_state)
    )
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Strict load mismatch for {}: missing={}, unexpected={}".format(
                arm,
                list(incompatible.missing_keys),
                list(incompatible.unexpected_keys),
            )
        )
    return model


def build_arm_structure(arm):
    """Build only the requested schema; caller must strict-load its state."""
    return wrap_source_model(build_original_p2(), arm)


def parameter_count(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {"total": int(total), "trainable": int(trainable)}


def tensor_sha256(tensor):
    cpu = tensor.detach().to("cpu").contiguous()
    return hashlib.sha256(cpu.numpy().tobytes(order="C")).hexdigest().upper()


def state_sha256(state_dict):
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        value = state_dict[key].detach().to("cpu").contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest().upper()


def shared_initialization_report(a0, a1):
    state0 = a0.state_dict()
    state1 = a1.state_dict()
    keys0 = set(state0)
    keys1 = set(state1)
    channel_keys = sorted(keys1 - keys0)
    if keys0 - keys1:
        raise RuntimeError("A0 contains keys absent from A1")
    if channel_keys != channel_specific_keys(state1):
        raise RuntimeError("State key difference is not the channel whitelist")
    rows = []
    for key in sorted(keys0):
        left = state0[key]
        right = state1[key]
        equal = bool(torch.equal(left, right))
        if not equal:
            raise RuntimeError("Shared tensor is not bitwise equal: {}".format(key))
        rows.append(
            {
                "key": key,
                "shape": list(left.shape),
                "dtype": str(left.dtype),
                "sha256": tensor_sha256(left),
                "bitwise_equal": True,
            }
        )
    return {
        "a0_key_count": len(keys0),
        "a1_key_count": len(keys1),
        "shared_tensor_count": len(rows),
        "channel_only_key_count": len(channel_keys),
        "channel_only_keys": channel_keys,
        "all_shared_bitwise_equal": True,
        "shared_tensors": rows,
    }


def build_equivalence_pair(seed):
    """Return current source p2 and an independent A1 wrapper with same state."""
    torch.manual_seed(int(seed))
    original = build_original_p2()
    independent_source = copy.deepcopy(original)
    wrapped = wrap_source_model(independent_source, A1_ARM)
    return original, wrapped


def zero_channel_parameters(model):
    if model.arm != A1_ARM:
        raise ValueError("Only the A1 model has channel parameters")
    with torch.no_grad():
        for block in model.blocks:
            for parameter in block.attn_chan.parameters():
                parameter.zero_()
    return model
