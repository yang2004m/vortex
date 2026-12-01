"""CPU tests on a genuine frozen-manifest image; never start training here."""
from __future__ import annotations

import csv
import gc
import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import geometry_model as gm


def main():
    torch.set_num_threads(4)
    manifest = gm.SOURCE_CHECKPOINT.parent / "input_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        first = next(csv.DictReader(handle))
    image_path = Path(first["absolute_path"])
    assert gm.sha256_file(image_path) == first["sha256"]
    image = Image.open(image_path).convert("L").resize((440, 440), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(image, dtype=np.float32) / 255.).unsqueeze(0).unsqueeze(0)
    x = (x - .5) / .5
    result = {"image": str(image_path), "image_sha256": first["sha256"], "cpu_threads": 4,
              "source_sha256": gm.sha256_file(gm.SOURCE_CHECKPOINT), "checks": {}}
    assert result["source_sha256"] == gm.SOURCE_SHA256
    baseline = gm.build_model(gm.SOURCE_CHECKPOINT, arm="baseline").eval()
    geometry = gm.build_model(gm.SOURCE_CHECKPOINT, arm="geometry").eval()
    assert set(baseline.state_dict()) == set(geometry.state_dict())
    assert all(torch.equal(value, geometry.state_dict()[key]) for key, value in baseline.state_dict().items())
    result["checks"]["paired_all_initial_tensors_identical"] = True
    old = gm._source_module().build_source_model().eval()
    old_payload = torch.load(gm.SOURCE_CHECKPOINT, map_location="cpu", weights_only=False)
    old.load_state_dict(old_payload["model"], strict=True)
    del old_payload
    spec = importlib.util.spec_from_file_location("_geometry_test_old_maps", gm.OLD_CODE / "map_evaluation.py")
    old_maps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_maps)
    assert gm.MAP_ORDER == old_maps.MAP_ORDER
    with torch.inference_mode():
        reference = old_maps.extract_maps(old, x)
        base = baseline.forward_bundle(x, return_maps=True)
        geometry.set_geometry_strength(0.)
        zero = geometry.forward_bundle(x, return_maps=True)
        torch.testing.assert_close(base["logits"], reference["logits"], rtol=0, atol=0)
        torch.testing.assert_close(zero["logits"], reference["logits"], rtol=0, atol=0)
        for key in gm.MAP_ORDER:
            torch.testing.assert_close(base["maps_native"][key], reference["maps_native"][key], rtol=0, atol=0)
            torch.testing.assert_close(zero["maps_native"][key], reference["maps_native"][key], rtol=0, atol=0)
        assert not base["geometry_targets"].requires_grad
        assert torch.isfinite(base["connection_bias"]).all()
        assert base["connection_bias"].min() >= 0 and base["connection_bias"].max() <= 1
        assert torch.count_nonzero(base["connection_bias"][:, :, 0]) == 0
        assert torch.count_nonzero(base["connection_bias"][:, :, :, 0]) == 0
        assert torch.count_nonzero(base["connection_bias"].diagonal(dim1=-2, dim2=-1)) == 0
        assert all(value.item() == 0 for value in baseline.geom_loss(base).values())
        result["checks"]["zero_geometry_bitwise_original_logits_and_four_maps"] = True
        result["checks"]["bias_finite_bounded_cls_and_diagonal_zero"] = True
        geometry.set_geometry_strength(.5)
        enabled = geometry.forward_bundle(x, return_maps=True)
        assert not torch.equal(enabled["logits"], zero["logits"]), "Soft geometry bias had no observable effect"
        logits_only = geometry.forward_logits(x)
        torch.testing.assert_close(logits_only, enabled["logits"], rtol=0, atol=0)
        for value in enabled["maps_native"].values():
            assert value.shape == (1, 1, 20, 20) and torch.isfinite(value).all()
        result["checks"]["enabled_geometry_changes_feature_path_and_logits_maps_agree"] = True
        geometry.set_geometry_strength(0.)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            autocast_reference = old_maps.extract_maps(old, x)
            autocast_baseline = baseline.forward_bundle(x, return_maps=True)
            autocast_geometry_zero = geometry.forward_bundle(x, return_maps=True)
            for item in (autocast_baseline, autocast_geometry_zero):
                torch.testing.assert_close(item["logits"], autocast_reference["logits"], rtol=0, atol=0)
                for key in gm.MAP_ORDER:
                    torch.testing.assert_close(item["maps_native"][key], autocast_reference["maps_native"][key],
                                               rtol=0, atol=0)
            geometry.set_geometry_strength(.5)
            amp_bundle = geometry.forward_bundle(x)
            amp_losses = geometry.geom_loss(amp_bundle)
            assert all(value.dtype == torch.float32 and torch.isfinite(value) for value in amp_losses.values())
        result["checks"]["cpu_bfloat16_zero_geometry_bitwise_original_logits_and_four_maps"] = True
        result["checks"]["auxiliary_losses_remain_finite_fp32_inside_autocast"] = True
    del old, baseline, reference, base, zero, enabled, logits_only
    del autocast_reference, autocast_baseline, autocast_geometry_zero, amp_bundle, amp_losses
    gc.collect()
    geometry.train()
    geometry.gradient_checkpointing = True
    before_injection = geometry.geometry_input.weight.detach().clone()
    before_aux = geometry.geometry_head.weight.detach().clone()
    optimizer = torch.optim.SGD(geometry.parameters(), lr=1e-4)
    bundle = geometry.forward_bundle(x)
    losses = geometry.geom_loss(bundle)
    assert all(torch.isfinite(value) for value in losses.values())
    auxiliary_gradients = torch.autograd.grad(.1 * losses["total"],
        (geometry.patch_embed.proj.weight, geometry.blocks[0].attn.qkv.weight,
         geometry.geometry_head.weight), retain_graph=True)
    assert all(torch.isfinite(value).all() and torch.count_nonzero(value) > 0 for value in auxiliary_gradients)
    result["auxiliary_only_gradient_l1"] = {
        key: float(value.abs().sum()) for key, value in zip(("patch_embed", "first_spatial_qkv", "auxiliary_head"), auxiliary_gradients)}
    loss = torch.nn.functional.cross_entropy(bundle["logits"], torch.tensor([int(first["class_id"])])) + .1 * losses["total"]
    loss.backward()
    gradients = {"input_adapter": geometry.geometry_input.weight.grad,
                 "auxiliary_head": geometry.geometry_head.weight.grad,
                 "backbone": geometry.blocks[0].attn.qkv.weight.grad,
                 "classifier": geometry.head.weight.grad}
    for key, gradient in gradients.items():
        assert gradient is not None and torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0, key
    result["gradient_l1"] = {key: float(value.abs().sum()) for key, value in gradients.items()}
    optimizer.step()
    assert not torch.equal(before_injection, geometry.geometry_input.weight)
    assert not torch.equal(before_aux, geometry.geometry_head.weight)
    result["checks"]["checkpointed_real_forward_backward_nonzero_finite_gradient_and_update"] = True
    result["auxiliary_losses"] = {key: float(value.detach()) for key, value in losses.items()}
    geometry.eval()
    with torch.inference_mode():
        expected = geometry.forward_bundle(x, return_maps=True)
    with tempfile.TemporaryDirectory(prefix="geometry_ppcam_test_", dir=Path(__file__).resolve().parent) as temporary:
        checkpoint = Path(temporary) / "test_checkpoint.pt"
        with checkpoint.open("wb") as handle:
            torch.save({"format_version": gm.FORMAT_VERSION, "model": geometry.state_dict(), "arm": geometry.arm,
                        "seed": geometry.seed, "metadata": {"geometry_strength": geometry.geometry_strength},
                        "source_checkpoint_sha256": geometry.source_checkpoint_sha256}, handle)
        reloaded, _ = gm.load_checkpoint(checkpoint)
        with torch.inference_mode():
            actual = reloaded.forward_bundle(x, return_maps=True)
        torch.testing.assert_close(actual["logits"], expected["logits"], rtol=0, atol=0)
        for key in gm.MAP_ORDER:
            torch.testing.assert_close(actual["maps_native"][key], expected["maps_native"][key], rtol=0, atol=0)
        result["checks"]["strict_checkpoint_reload_bitwise_logits_and_four_maps"] = True
    result["parameters_total"] = sum(p.numel() for p in geometry.parameters())
    result["parameters_new"] = sum(p.numel() for module in (geometry.geometry_input, geometry.geometry_head)
                                   for p in module.parameters())
    result["status"] = "passed"
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
