"""Isolated morphology arms around the frozen serial spatial-channel PPCAM.

The legacy double residual, serial S -> C dependency and PSAM algebra are
preserved exactly. No handcrafted geometry is computed in this module.

The lightweight 80 x 80 image branch is inspired by multiresolution HRNet/FPN
fusion; it is not an implementation of the original HRNet architecture. Its
zero-initialized two-class residual head is added to the original SAF. Logits
are *always* original 20 x 20 GAP + strength * GAP(residual80), preserving the
source GAP numerical path. At zero residual the four evaluation maps follow
the original 20 x 20 multiplication -> 440 x 440 resize path exactly.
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

from structure_modules import deterministic_bilinear_resize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OLD_CODE = PROJECT_ROOT / "补充实验_任务1_2_4_5" / "code"
SOURCE_CHECKPOINT = Path(r"D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt")
SOURCE_SHA256 = "4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e"
SOURCE_EPOCH = 96
ARMS = ("baseline", "highres", "dsconv", "c4", "graph", "ridge_bce", "cldice", "dino")
MAP_ORDER = ("M0_SAF_only", "M1_SA_x_SAF", "M2_PSA_only", "M3_PSA_x_SAF")
FORMAT_VERSION = "morphology_ppcam_v1"
NEW_PARAMETER_PREFIX = "morph_"
_SHARED_NEW_PREFIXES = ("morph_stem.", "morph_lateral.", "morph_fusion.",
                        "morph_residual_head.", "morph_arc_head.")
_CONFIG_DEFAULTS = {
    "architecture": FORMAT_VERSION,
    "image_size": 440,
    "backbone_grid": 20,
    "branch_size": 80,
    "branch_width": 32,
    "student_dense_dim": 384,
    "snake_kernel_size": 7,
    "graph_steps": 2,
    "fixed_target_class": 1,
    "classification_rule": "original_gap20_plus_strength_times_residual_gap80",
    "zero_residual_map_rule": "original_fuse20_then_resize440",
    "active_residual_map_rule": "upsample_sa_psa20_fuse_with_saf80_then_resize440",
    "branch_description": "lightweight_multiresolution_stem_lateral_not_original_hrnet",
    "branch_resize_rule": "deterministic_four_corner_gather_bilinear_align_corners_false",
    "legacy_map_resize_rule": "aten_no_grad_deterministic_gather_for_differentiable_cuda",
}


def _source_module():
    name = "_morphology_frozen_backbone_variants"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, OLD_CODE / "backbone_variants.py")
        if spec is None or spec.loader is None:
            raise ImportError(str(OLD_CODE / "backbone_variants.py"))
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


def state_sha256(state):
    """Digest tensor names, dtypes, shapes and bytes in canonical key order."""
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        # uint8 view also supports bfloat16 states without a NumPy bfloat dtype.
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def shared_state_sha256(model):
    """All legacy tensors plus the shared stem/lateral/fusion/two heads."""
    state = {name: value for name, value in model.state_dict().items()
             if not name.startswith(NEW_PARAMETER_PREFIX) or name.startswith(_SHARED_NEW_PREFIXES)}
    return state_sha256(state)


def _model_config(source, requested=None):
    config = {**_CONFIG_DEFAULTS, "backbone_embed_dim": int(source.embed_dim),
              "backbone_depth": len(source.blocks), "num_classes": int(source.num_classes)}
    if requested is None:
        return config
    if not isinstance(requested, dict):
        raise ValueError("model_config must be a dictionary")
    unknown = set(requested) - set(config)
    if unknown:
        raise ValueError(f"Unknown architecture config fields: {sorted(unknown)}")
    # Architecture is intentionally fixed for the prespecified comparison.
    differing = {key: (config[key], value) for key, value in requested.items()
                 if value != config[key]}
    if differing:
        raise ValueError(f"Unsupported architecture config: {differing}")
    return config


class SerialSourceBlock(nn.Module):
    """Original Block2 without its expensive eval-only full PSAM by default.

    This is GeometryBlock's strength-zero path, using the original attention
    module itself. It deliberately does not simplify the outer residual.
    """
    def __init__(self, source):
        super().__init__()
        self.norm1, self.attn = source.norm1, source.attn
        self.norm2, self.norm3 = source.norm2, source.norm3
        self.attn_chan = source.attn_chan
        self.drop_path, self.mlp = source.drop_path, source.mlp

    def forward(self, x, return_maps=False):
        original = x
        spatial, weights, q, k, scale = self.attn(self.norm1(x))
        spatial_updated = x + spatial
        cls, patches = spatial_updated[:, :1], spatial_updated[:, 1:]
        channel, channel_weights = self.attn_chan(self.norm3(patches))
        attended = torch.cat((cls, patches + channel), dim=1)
        x = original + self.drop_path(attended)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        if not return_maps:
            return x
        # Keep full q@Wc and k@Wc operations: the source FP32 algebra and
        # rounding must remain identical, including CLS -> patch extraction.
        q2, k2 = q @ channel_weights, k @ channel_weights
        psa = ((q2 @ k2.transpose(-2, -1)) * scale).softmax(dim=-1)
        return x, weights.mean(dim=1)[:, 0, 1:], psa.mean(dim=1)[:, 0, 1:]


def _conv_norm_gelu(in_channels, out_channels, kernel=3, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, stride=stride,
                                   padding=kernel // 2, bias=False),
                         nn.GroupNorm(8, out_channels), nn.GELU())


def _legacy_map_resize(value, size):
    """Keep old inference rounding; make optional CUDA map gradients strict.

    The production map evaluator runs under inference_mode. Its original
    20 -> 440 ATen interpolation must stay bitwise unchanged at zero residual.
    CUDA bilinear backward is nondeterministic, so an explicitly requested
    differentiable map uses the deterministic four-corner implementation.
    """
    if value.is_cuda and value.requires_grad and torch.is_grad_enabled():
        return deterministic_bilinear_resize(value, size=tuple(size))
    return F.interpolate(value, size=tuple(size), mode="bilinear", align_corners=False)


class MorphologyPPCAM(nn.Module):
    def __init__(self, source, arm="highres", seed=2026, model_config=None):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}; choose {ARMS}")
        if int(source.num_classes) != 2:
            raise ValueError("The frozen experiment requires exactly two classes")
        self.arm, self.seed, self.variant = arm, int(seed), "spatial_channel"
        self.model_config = _model_config(source, model_config)
        self.num_classes = source.num_classes
        self.num_features = self.embed_dim = source.embed_dim
        self.patch_embed = source.patch_embed
        self.cls_token, self.pos_embed = source.cls_token, source.pos_embed
        self.pos_drop = source.pos_drop
        self.blocks = nn.ModuleList(SerialSourceBlock(block) for block in source.blocks)
        self.norm, self.head, self.avgpool = source.norm, source.head, source.avgpool
        self.gradient_checkpointing = False
        self.branch_strength = 0.
        self.source_checkpoint_sha256 = None
        self.source_checkpoint_epoch = None
        width = self.model_config["branch_width"]
        # A separate stream makes shared tensors arm-independent even when
        # dedicated structural modules draw different numbers of RNG values.
        # fork_rng also preserves the caller's stream for data augmentation.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed + 104729)
            self.morph_stem = nn.Sequential(
                _conv_norm_gelu(1, 16, kernel=5, stride=2),
                _conv_norm_gelu(16, width, stride=2),
            )
            self.morph_lateral = nn.Sequential(nn.Conv2d(self.embed_dim, width, 1, bias=False),
                                               nn.GroupNorm(8, width), nn.GELU())
            self.morph_fusion = _conv_norm_gelu(width, width)
            self.morph_residual_head = nn.Conv2d(width, self.num_classes, 3, padding=1)
            self.morph_arc_head = nn.Conv2d(width, 1, 1)
            nn.init.zeros_(self.morph_residual_head.weight)
            nn.init.zeros_(self.morph_residual_head.bias)
            nn.init.normal_(self.morph_arc_head.weight, std=.01)
            nn.init.zeros_(self.morph_arc_head.bias)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed + 130363)
            if arm == "dsconv":
                from structure_modules import DynamicSnakeBlock
                self.morph_structure = DynamicSnakeBlock(width, width,
                    kernel_size=self.model_config["snake_kernel_size"])
            elif arm == "c4":
                from structure_modules import C4EquivariantBlock
                self.morph_structure = C4EquivariantBlock(width, width)
            elif arm == "graph":
                from structure_modules import SoftGridGraph
                self.morph_structure = SoftGridGraph(width, width,
                    steps=self.model_config["graph_steps"])
            else:
                self.morph_structure = nn.Identity()
            if arm == "dino":
                self.morph_student_head = nn.Conv2d(self.embed_dim,
                    self.model_config["student_dense_dim"], 1)
                nn.init.normal_(self.morph_student_head.weight, std=.01)
                nn.init.zeros_(self.morph_student_head.bias)
        self.shared_initial_state_sha256 = shared_state_sha256(self)

    @property
    def effective_strength(self):
        return 0. if self.arm == "baseline" else self.branch_strength

    def set_branch_strength(self, strength):
        value = float(strength)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("branch_strength must be finite in [0,1]")
        self.branch_strength = value
        return self

    def checkpoint_metadata(self):
        """Fields to save alongside model/optimizer/scheduler in a checkpoint."""
        return {"format_version": FORMAT_VERSION, "arm": self.arm, "seed": self.seed,
                "model_config": dict(self.model_config), "branch_strength": self.branch_strength,
                "source_checkpoint_sha256": self.source_checkpoint_sha256,
                "source_checkpoint_epoch": self.source_checkpoint_epoch,
                "shared_initial_state_sha256": self.shared_initial_state_sha256}

    def _backbone(self, inputs, return_maps):
        x = self.patch_embed(inputs)
        if x.shape[1:] != (400, self.embed_dim):
            raise ValueError("Expected backbone patches [B,400,embed_dim]")
        x = torch.cat((self.cls_token.expand(inputs.shape[0], -1, -1), x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        sa_layers, psa_layers = [], []
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and not return_maps:
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(block, x, use_reentrant=False)
            elif return_maps:
                x, sa, psa = block(x, return_maps=True)
                sa_layers.append(sa)
                psa_layers.append(psa)
            else:
                x = block(x)
        x = self.norm(x)
        grid = x[:, 1:].reshape(inputs.shape[0], 20, 20, self.embed_dim).permute(0, 3, 1, 2).contiguous()
        return grid, sa_layers, psa_layers

    def _highres(self, inputs, grid):
        size = self.model_config["branch_size"]
        width = self.model_config["branch_width"]
        if self.arm == "baseline":
            # Baseline has the identical shared initialization but executes
            # only the legacy path. Its new parameters never affect logits.
            features = grid.new_zeros((inputs.shape[0], width, size, size))
            return features, grid.new_zeros((inputs.shape[0], 2, size, size)), grid.new_zeros((inputs.shape[0], 1, size, size))
        # Use the same deterministic algorithm in training and inference.
        # ATen bilinear interpolation's CUDA backward uses atomic addition.
        stem = deterministic_bilinear_resize(self.morph_stem(inputs), size=(size, size))
        lateral = self.morph_lateral(grid)
        if self.arm == "graph":
            # Message passing remains on the 20 x 20 node grid.
            lateral = self.morph_structure(lateral)
        elif self.arm in {"dsconv", "c4"}:
            stem = self.morph_structure(stem)
        features = self.morph_fusion(stem + deterministic_bilinear_resize(lateral, size=(size, size)))
        return features, self.morph_residual_head(features), self.morph_arc_head(features)

    def forward_bundle(self, inputs, return_maps=False):
        if inputs.ndim != 4 or inputs.shape[1:] != (1, 440, 440):
            raise ValueError("Expected normalized grayscale inputs [B,1,440,440]")
        grid, sa_layers, psa_layers = self._backbone(inputs, return_maps)
        saf20 = self.head(grid)
        original_logits = self.avgpool(saf20).flatten(1)
        features, residual80, arc_logits80 = self._highres(inputs, grid)
        strength = self.effective_strength
        zero_residual = not strength
        if (not self.training or return_maps) and strength:
            zero_residual = not bool(torch.count_nonzero(residual80.detach()).item())
        # Even during training, a zero head retains the exact source GAP
        # baseline while the additive residual head still receives gradients.
        logits = original_logits if not strength else original_logits + strength * self.avgpool(residual80).flatten(1)
        if not self.training and zero_residual:
            logits = original_logits
        saf80 = deterministic_bilinear_resize(saf20, size=(80, 80))
        if strength:
            saf80 = saf80 + strength * residual80
        bundle = {"logits": logits, "saf_all": saf80, "saf_all20": saf20,
                  "branch_features80": features, "arc_logits80": arc_logits80,
                  "residual_saf80": residual80, "branch_strength": strength}
        if self.arm == "dino":
            bundle["student_dense20"] = self.morph_student_head(grid)
        if return_maps:
            sa = torch.stack(sa_layers).sum(0).reshape(inputs.shape[0], 1, 20, 20)
            psa = torch.stack(psa_layers).sum(0).reshape(inputs.shape[0], 1, 20, 20)
            if zero_residual:
                saf, sa_used, psa_used = saf20[:, 1:2], sa, psa
                # Explicitly return the original logits (no scalar add) in
                # the exact-equivalence evaluation case.
                if not self.training:
                    bundle["logits"] = original_logits
            else:
                saf = saf80[:, 1:2]
                sa_used = deterministic_bilinear_resize(sa, size=(80, 80))
                psa_used = deterministic_bilinear_resize(psa, size=(80, 80))
            native = dict(zip(MAP_ORDER, (F.relu(saf), F.relu(sa_used * saf),
                                          F.relu(psa_used), F.relu(psa_used * saf))))
            bundle.update({"sa": sa, "psa": psa, "maps_native": native,
                           "maps": {name: _legacy_map_resize(value, size=(440, 440))
                                    for name, value in native.items()},
                           "maps_native_size": int(saf.shape[-1]),
                           "zero_residual_original_map_path": zero_residual,
                           "pred_cls": bundle["logits"].argmax(1),
                           "selected_class": torch.ones(inputs.shape[0], device=inputs.device, dtype=torch.long)})
        return bundle

    def forward_logits(self, inputs):
        return self.forward_bundle(inputs, return_maps=False)["logits"]

    def forward(self, inputs):
        return self.forward_logits(inputs)


def build_model(checkpoint=None, arm="highres", seed=2026, device="cpu", model_config=None):
    """Build with paired RNG-preserving initialization and strict frozen load.

    A provided source checkpoint must have the prespecified SHA, regardless
    of path. None is reserved for tests and restoring a complete checkpoint;
    production training passes SOURCE_CHECKPOINT explicitly.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; choose {ARMS}")
    digest, source_epoch = None, None
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        source = _source_module().build_source_model()
        if checkpoint is not None:
            path = Path(checkpoint).resolve()
            digest = sha256_file(path)
            if digest != SOURCE_SHA256:
                raise ValueError("Frozen source checkpoint SHA256 mismatch")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(payload, dict) or "model" not in payload:
                raise ValueError("Source checkpoint must contain model")
            source.load_state_dict(payload["model"], strict=True)
            source_epoch = payload.get("epoch")
            if source_epoch is not None and int(source_epoch) != SOURCE_EPOCH:
                raise ValueError(f"Frozen source epoch must be {SOURCE_EPOCH}")
            del payload
        model = MorphologyPPCAM(source, arm=arm, seed=seed, model_config=model_config)
    model.source_checkpoint_sha256 = digest
    model.source_checkpoint_epoch = source_epoch
    return model.to(device)


def load_checkpoint(path, device="cpu"):
    """Strict complete restore including explicit architecture and strength."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError("Morphology checkpoint must contain model state")
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError("Missing or unsupported morphology checkpoint format_version")
    config = payload.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("Checkpoint config must be a dictionary")
    arm = payload.get("arm", config.get("arm"))
    if arm not in ARMS:
        raise ValueError("Checkpoint has no recognized morphology arm")
    architecture = payload.get("model_config", config.get("model_config"))
    expected_keys = set(_CONFIG_DEFAULTS) | {"backbone_embed_dim", "backbone_depth", "num_classes"}
    if not isinstance(architecture, dict) or set(architecture) != expected_keys:
        raise ValueError("Checkpoint must record the complete model_config architecture")
    seed = int(payload.get("seed", config.get("seed", 2026)))
    model = build_model(arm=arm, seed=seed, device="cpu", model_config=architecture)
    model.load_state_dict(payload["model"], strict=True)
    strength = payload.get("branch_strength", payload.get("metadata", {}).get("branch_strength"))
    if strength is None:
        raise ValueError("Checkpoint must record branch_strength")
    model.set_branch_strength(strength)
    model.source_checkpoint_sha256 = payload.get("source_checkpoint_sha256", config.get("source_checkpoint_sha256"))
    model.source_checkpoint_epoch = payload.get("source_checkpoint_epoch", config.get("source_checkpoint_epoch"))
    model.shared_initial_state_sha256 = payload.get("shared_initial_state_sha256", model.shared_initial_state_sha256)
    return model.to(device).eval(), payload
