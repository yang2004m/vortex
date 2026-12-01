"""Small CPU unit checks; opt-in one-real-image frozen source equivalence.

Run with the audited Python interpreter and -B. The default uses a tiny
source with the genuine 20 x 20 token contract and never starts training.
--source-equivalence additionally reads the immutable real checkpoint/image.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F

import morphology_model as mm


class FakeSpatialAttention(nn.Module):
    def __init__(self, dim=16, heads=2):
        super().__init__()
        self.num_heads, self.scale, self.vis = heads, (dim // heads) ** -.5, False
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.attn_drop, self.proj_drop = nn.Identity(), nn.Identity()

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        weights = ((q @ k.transpose(-2, -1)) * self.scale).softmax(-1)
        x = (self.attn_drop(weights) @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(x)), weights, q, k, self.scale


class FakeChannelAttention(FakeSpatialAttention):
    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        weights = ((q.transpose(-2, -1) @ k) * self.scale).softmax(-1)
        x = (v @ self.attn_drop(weights).transpose(-2, -1)).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(x)), weights


class FakeBlock(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(dim) for _ in range(3))
        self.attn, self.attn_chan = FakeSpatialAttention(dim), FakeChannelAttention(dim)
        self.drop_path = nn.Identity()
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))


class FakePatchEmbed(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.proj = nn.Conv2d(1, dim, 22, stride=22)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class FakeSource(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_classes, self.embed_dim = 2, 16
        self.patch_embed = FakePatchEmbed(self.embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 401, self.embed_dim) * .01)
        self.pos_drop = nn.Identity()
        self.blocks = nn.ModuleList([FakeBlock(self.embed_dim)])
        self.norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Conv2d(self.embed_dim, 2, 3, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)


def fake_reference(source, x):
    """Independent transcription of source Block2 and original map evaluation."""
    value = source.patch_embed(x)
    value = source.pos_drop(torch.cat((source.cls_token.expand(x.shape[0], -1, -1), value), 1)
                            + source.pos_embed)
    sa_layers, psa_layers = [], []
    for block in source.blocks:
        spatial, weights, q, k, scale = block.attn(block.norm1(value))
        spatial_updated = value + spatial
        cls = torch.unsqueeze(spatial_updated[:, 0, :], dim=1)
        patches = spatial_updated[:, 1:]
        channel, channel_weights = block.attn_chan(block.norm3(patches))
        attended = torch.cat((cls, patches + channel), dim=1)
        value = value + block.drop_path(attended)
        value = value + block.drop_path(block.mlp(block.norm2(value)))
        psa = (((q @ channel_weights) @ (k @ channel_weights).transpose(-2, -1)) * scale).softmax(-1)
        sa_layers.append(weights.mean(1)[:, 0, 1:])
        psa_layers.append(psa.mean(1)[:, 0, 1:])
    grid = source.norm(value)[:, 1:].reshape(x.shape[0], 20, 20, source.embed_dim).permute(0, 3, 1, 2).contiguous()
    saf = source.head(grid)
    sa = torch.stack(sa_layers).sum(0).reshape(x.shape[0], 1, 20, 20)
    psa = torch.stack(psa_layers).sum(0).reshape(x.shape[0], 1, 20, 20)
    native = dict(zip(mm.MAP_ORDER, (F.relu(saf[:, 1:2]), F.relu(sa * saf[:, 1:2]),
                                    F.relu(psa), F.relu(psa * saf[:, 1:2]))))
    return {"logits": source.avgpool(saf).flatten(1), "maps_native": native,
            "maps": {k: F.interpolate(v, (440, 440), mode="bilinear", align_corners=False)
                     for k, v in native.items()}}


def _exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def unit_checks():
    result = {"checks": {}, "arm_parameters": {}}
    torch.manual_seed(937)
    x = torch.randn(1, 1, 440, 440)
    source_factory = SimpleNamespace(build_source_model=FakeSource)
    rng_before = torch.random.get_rng_state().clone()
    shared_digest = None
    with mock.patch.object(mm, "_source_module", return_value=source_factory):
        for arm in mm.ARMS:
            model = mm.build_model(arm=arm, seed=2026).eval()
            _exact(torch.random.get_rng_state(), rng_before)
            digest = mm.shared_state_sha256(model)
            if shared_digest is None:
                shared_digest = digest
            assert digest == shared_digest == model.shared_initial_state_sha256, arm
            # Rebuild source with the same canonical seed, without relying on
            # wrapper internals for the expected branch/map arithmetic.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(2026)
                original = FakeSource().eval()
            with torch.inference_mode():
                reference = fake_reference(original, x)
                model.set_branch_strength(.5)
                bundle = model.forward_bundle(x, return_maps=True)
                _exact(bundle["logits"], reference["logits"])
                _exact(model.forward_logits(x), reference["logits"])
                for name in mm.MAP_ORDER:
                    _exact(bundle["maps_native"][name], reference["maps_native"][name])
                    _exact(bundle["maps"][name], reference["maps"][name])
                assert bundle["saf_all"].shape == (1, 2, 80, 80)
                assert bundle["branch_features80"].shape == (1, 32, 80, 80)
                assert bundle["arc_logits80"].shape == (1, 1, 80, 80)
                assert bundle["maps_native_size"] == 20
                assert torch.all(bundle["selected_class"] == 1)
                if arm == "dino":
                    assert bundle["student_dense20"].shape == (1, 384, 20, 20)
                else:
                    assert "student_dense20" not in bundle
                if arm != "baseline":
                    model.morph_residual_head.bias.fill_(.1)
                    active = model.forward_bundle(x, return_maps=True)
                    assert active["maps_native_size"] == 80
                    assert not active["zero_residual_original_map_path"]
                    assert not torch.equal(active["logits"], reference["logits"])
                    _exact(active["logits"], model.forward_logits(x))
                    model.set_branch_strength(0.)
                    disabled = model.forward_bundle(x, return_maps=True)
                    _exact(disabled["logits"], reference["logits"])
                    for name in mm.MAP_ORDER:
                        _exact(disabled["maps"][name], reference["maps"][name])
                    model.set_branch_strength(.5)
                    model.morph_residual_head.bias.zero_()
            result["arm_parameters"][arm] = sum(p.numel() for p in model.parameters())
            del model, original, reference, bundle
        result["shared_initial_state_sha256"] = shared_digest
        result["checks"]["all_eight_arms_shared_initialization_rng_and_zero_source_equivalence"] = True
        result["checks"]["all_arms_shapes_fixedclass1_and_active80_disabled20_map_paths"] = True

        # The new branch uses the same deterministic gather resize under
        # both grad-enabled training and no-grad inference. The old zero
        # residual map resize remains separately covered above and on source.
        resize_model = mm.build_model(arm="highres").eval().set_branch_strength(.5)
        with torch.inference_mode():
            evaluation = resize_model.forward_bundle(x)
        resize_model.train()
        training = resize_model.forward_bundle(x)
        for name in ("branch_features80", "arc_logits80", "saf_all", "logits"):
            _exact(training[name], evaluation[name])
        assert resize_model.model_config["branch_resize_rule"] == \
            "deterministic_four_corner_gather_bilinear_align_corners_false"
        result["checks"]["deterministic_new_branch_resize_train_eval_forward_identical"] = True
        del resize_model, evaluation, training

        # At zero head, classification alone must update the new head, then
        # reach stem/lateral in later steps; aux losses reach them immediately.
        model = mm.build_model(arm="highres").train().set_branch_strength(.5)
        model.gradient_checkpointing = True
        bundle = model.forward_bundle(x)
        loss = F.cross_entropy(bundle["logits"], torch.tensor([1]))
        loss.backward()
        for parameter in (model.morph_residual_head.weight, model.head.weight,
                          model.blocks[0].attn.qkv.weight):
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad) > 0
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        bundle = model.forward_bundle(x)
        loss = F.cross_entropy(bundle["logits"], torch.tensor([1])) + F.binary_cross_entropy_with_logits(
            bundle["arc_logits80"], torch.ones_like(bundle["arc_logits80"]))
        loss.backward()
        for name in ("morph_stem.0.0.weight", "morph_lateral.0.weight", "morph_arc_head.weight"):
            gradient = dict(model.named_parameters())[name].grad
            assert gradient is not None and torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0, name
        result["checks"]["checkpointed_two_step_head_branch_backbone_and_auxiliary_gradients"] = True
        model.eval()
        with torch.inference_mode():
            expected = model.forward_bundle(x, return_maps=True)
        with tempfile.TemporaryDirectory(prefix="morphology_model_test_", dir=Path(__file__).resolve().parent) as tmp:
            path = Path(tmp) / "strict.pt"
            payload = {"model": model.state_dict(), **model.checkpoint_metadata()}
            torch.save(payload, path)
            restored, _ = mm.load_checkpoint(path)
            with torch.inference_mode():
                actual = restored.forward_bundle(x, return_maps=True)
            _exact(expected["logits"], actual["logits"])
            for name in mm.MAP_ORDER:
                _exact(expected["maps"][name], actual["maps"][name])
            # Missing config/strength, unknown config and missing tensor must
            # all fail instead of silently loading a different architecture.
            corruptions = []
            for field in ("model_config", "branch_strength"):
                corrupted = copy.copy(payload)
                corrupted.pop(field)
                corruptions.append(corrupted)
            corrupted = copy.copy(payload)
            corrupted["model_config"] = {**payload["model_config"], "branch_width": 64}
            corruptions.append(corrupted)
            corrupted = copy.copy(payload)
            corrupted["model"] = {k: v for k, v in payload["model"].items() if k != "head.weight"}
            corruptions.append(corrupted)
            for corrupted in corruptions:
                torch.save(corrupted, path)
                try:
                    mm.load_checkpoint(path)
                except (ValueError, RuntimeError):
                    pass
                else:
                    raise AssertionError("Malformed checkpoint was accepted")
        result["checks"]["strict_complete_architecture_reload_bitwise_and_malformed_rejected"] = True
        for value in (-.1, 1.1, float("nan"), float("inf")):
            try:
                model.set_branch_strength(value)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid branch strength accepted")
        try:
            model.forward_logits(torch.zeros(1, 1, 224, 224))
        except ValueError:
            pass
        else:
            raise AssertionError("Wrong input dimensions accepted")
        result["checks"]["strength_and_input_contracts_rejected"] = True
    return result


def source_equivalence():
    import numpy as np
    from PIL import Image
    source_sha = mm.sha256_file(mm.SOURCE_CHECKPOINT)
    assert source_sha == mm.SOURCE_SHA256
    manifest = mm.SOURCE_CHECKPOINT.parent / "input_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    image_path = Path(row["absolute_path"])
    assert mm.sha256_file(image_path) == row["sha256"]
    with Image.open(image_path) as image:
        pixels = np.array(image.convert("L").resize((440, 440), Image.Resampling.BILINEAR), dtype=np.float32) / 255.
    x = torch.from_numpy((pixels - .5) / .5).unsqueeze(0).unsqueeze(0)
    original = mm._source_module().build_source_model().eval()
    payload = torch.load(mm.SOURCE_CHECKPOINT, map_location="cpu", weights_only=False)
    original.load_state_dict(payload["model"], strict=True)
    source_epoch = payload.get("epoch")
    del payload
    spec = importlib.util.spec_from_file_location("_morphology_test_original_maps", mm.OLD_CODE / "map_evaluation.py")
    old_maps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_maps)
    assert old_maps.MAP_ORDER == mm.MAP_ORDER
    with torch.inference_mode():
        reference = old_maps.extract_maps(original, x)
    del original
    gc.collect()
    model = mm.build_model(mm.SOURCE_CHECKPOINT, arm="highres").eval().set_branch_strength(.5)
    with torch.inference_mode():
        actual = model.forward_bundle(x, return_maps=True)
        _exact(actual["logits"], reference["logits"])
        _exact(model.forward_logits(x), reference["logits"])
        for name in mm.MAP_ORDER:
            _exact(actual["maps_native"][name], reference["maps_native"][name])
            _exact(actual["maps"][name], reference["maps"][name])
    return {"source_checkpoint": str(mm.SOURCE_CHECKPOINT), "source_sha256": source_sha,
            "source_epoch": source_epoch, "image": str(image_path), "image_sha256": row["sha256"],
            "shared_initial_state_sha256": model.shared_initial_state_sha256,
            "checks": {"real_source_logits_and_four_native_and_resized_maps_bitwise_equal": True}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-equivalence", action="store_true")
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    # CPU tests also exercise the strict policy used by the GPU runner; this
    # does not replace the separate all-arm CUDA forward/backward smoke.
    torch.use_deterministic_algorithms(True)
    result = {"cpu_threads": 4, "unit": unit_checks() if not args.source_only else None}
    if args.source_equivalence or args.source_only:
        result["source_equivalence"] = source_equivalence()
    result["status"] = "passed"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
