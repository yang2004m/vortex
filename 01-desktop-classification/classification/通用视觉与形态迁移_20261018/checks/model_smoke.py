"""Short CPU acceptance of target geometry, losses, decoding, and freezing."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from losses import (TargetCollisionError, detection_targets, loss_normalizers,
                    masked_reconstruction_loss, supervised_loss)
from model import GeometryDetector, decode_detections


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fabricated_outputs(batch_size=2):
    generator = torch.Generator().manual_seed(70)
    def random(channels):
        return torch.randn(batch_size, channels, 56, 56, generator=generator, requires_grad=True)
    return dict(center_logits=random(1), wh=torch.nn.functional.softplus(random(2)) * 4,
                offset=random(2).sigmoid(), curve_logits=random(1),
                tangent=torch.nn.functional.normalize(random(2), dim=1),
                reconstruction=random(1).sigmoid())


def run():
    torch.set_num_threads(2)
    torch.manual_seed(10)
    checked = []
    boxes = [[[12., 20., 52., 76.], [120., 90., 168., 154.]], []]
    targets = detection_targets(boxes)
    assert targets["object_count"] == 2 and int(targets["regression_valid"].sum()) == 2
    # A perfect heatmap/wh/offset must decode exactly, including empty images.
    logits = torch.full((2, 1, 56, 56), -30.)
    logits[targets["regression_valid"].bool()] = 30.
    decoded = decode_detections(dict(center_logits=logits, wh=targets["wh"], offset=targets["offset"]))
    actual = sorted([[d[k] for k in ("x1", "y1", "x2", "y2")] for d in decoded[0]])
    assert actual == sorted(boxes[0]) and decoded[1] == []
    checked.append("perfect-target two-object xyxy round-trip, empty image, fixed absolute confidence")
    # Weak, nonconstant scores must stay absent: no min/max renormalization.
    weak = logits.clone().fill_(-8.)
    weak[0, 0, 10, 10] = -7.
    assert decode_detections(dict(center_logits=weak, wh=targets["wh"], offset=targets["offset"])) == [[], []]
    checked.append("weak nonconstant map does not create detections")
    try:
        detection_targets([[[10., 10., 20., 20.], [11., 11., 20., 20.]]])
    except TargetCollisionError as error:
        assert "boxes 0 and 1" in str(error)
    else:
        raise AssertionError("Same-cell collision was silently accepted")
    checked.append("same-cell regression collision explicitly rejected")
    curve = torch.zeros(2, 1, 56, 56)
    curve[0, 0, 10:20, 10:20] = 1.
    tangent = torch.zeros(2, 2, 56, 56)
    tangent[:, 0] = 1.
    batch = dict(boxes=boxes, curve=curve, tangent=tangent, tangent_valid=curve.clone())
    output = fabricated_outputs()
    full, metrics = supervised_loss(output, batch)
    assert torch.isfinite(full) and metrics["object_count"] == 2
    shared = loss_normalizers(batch)
    parts = []
    for index in range(2):
        chunk_output = {name: value[index:index+1] for name, value in output.items()}
        chunk_batch = {name: value[index:index+1] for name, value in batch.items()}
        chunk_batch["loss_normalizers"] = shared
        parts.append(supervised_loss(chunk_output, chunk_batch)[0])
    assert torch.allclose(full, sum(parts), rtol=2e-6, atol=2e-5), (float(full), float(sum(parts)))
    full.backward()
    assert all(torch.isfinite(value.grad).all() for value in output.values() if value.is_leaf and value.grad is not None)
    checked.append("full-batch == split microbatch sums with unequal and zero object/direction counts")
    empty = dict(boxes=[[], []], curve=torch.zeros_like(curve), tangent=tangent, tangent_valid=torch.zeros_like(curve))
    value, empty_metrics = supervised_loss(fabricated_outputs(), empty)
    assert torch.isfinite(value) and empty_metrics["object_count"] == 0 and empty_metrics["tangent"] == 0.
    checked.append("all-negative images and all-invalid tangents have finite losses")
    image = torch.rand(2, 3, 224, 224)
    mask = torch.zeros(2, 1, 56, 56)
    mask[0, :, :20] = 1.
    mask[1, :, :10] = 1.
    reconstruction, _ = masked_reconstruction_loss(output, image, mask)
    micro = sum(masked_reconstruction_loss({k: v[i:i+1] for k, v in output.items()},
                    image[i:i+1], mask[i:i+1], normalizer=float(mask.sum()))[0] for i in range(2))
    assert torch.allclose(reconstruction, micro, rtol=2e-6)
    checked.append("masked reconstruction uses covered pixels and exact effective-batch denominator")
    model = GeometryDetector(ROOT / "assets", pretrained=True).train()
    assert model.training and not model.encoder.training
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    frozen_before = {name: tensor.detach().clone() for name, tensor in model.encoder.named_parameters()
                     if name in ("cls_token", "patch_embed.proj.weight", "norm.weight")}
    result = model(image[:1])
    for name, value in result.items():
        channels = 2 if name in ("wh", "offset", "tangent") else 1
        assert value.shape == (1, channels, 56, 56) and torch.isfinite(value).all(), name
    assert torch.allclose(result["tangent"].square().sum(1), torch.ones(1, 56, 56), atol=2e-5)
    actual_loss, actual_metrics = supervised_loss(result, {k: v[:1] for k, v in batch.items()})
    actual_loss.backward()
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
    assert model.center_head[-1].weight.grad is not None and torch.isfinite(model.center_head[-1].weight.grad).all()
    assert model.curve_head[-1].weight.grad is not None and model.tangent_head[-1].weight.grad is not None
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    optimizer.step()
    for name, tensor in model.encoder.named_parameters():
        if name in frozen_before:
            assert torch.equal(tensor, frozen_before[name]), name
    checked.append("official strict-loaded DINO forward, output contracts, finite backward, frozen encoder after optimizer step")
    state = model.state_dict()
    model.load_state_dict(state, strict=True)
    checked.append("complete detector state_dict strict reload")
    report = dict(status="PASS", device="cpu", checks=checked,
                  total_parameters=sum(p.numel() for p in model.parameters()),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  model_sha256=sha(ROOT / "code/model.py"), losses_sha256=sha(ROOT / "code/losses.py"),
                  self_sha256=sha(__file__), fabricated_stress_loss=metrics,
                  initialized_model_loss=actual_metrics,
                  output_shapes={k: list(v.shape) for k, v in result.items()})
    (ROOT / "checks/model_acceptance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
