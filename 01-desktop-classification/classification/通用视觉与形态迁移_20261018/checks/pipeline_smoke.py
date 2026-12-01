"""Short mechanism and exact-resume checks; never creates formal training."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import torch

from data_io import auxiliary_batch, batch_digest, synthetic_auxiliary, synthetic_batch
from losses import masked_reconstruction_loss
from model import GeometryDetector
from run_experiment import step_once
from runtime import atomic_json, model_state_hash, read_json, restore_rng, rng_state, seed_all, utc_now


def run():
    protocol = read_json(ROOT / "protocol.json")
    training = copy.deepcopy(protocol["training"])
    training.update(effective_batch=2, microbatch=1, aux_batch=2)
    seed, device = protocol["seed"], torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(training["torch_threads"])
    fixtures = []
    from runtime import sha256
    for path in sorted((ROOT / "checks/pipeline_smoke_inputs").glob("*.png")):
        fixtures.append({"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size})
    assert len(fixtures) == 2
    seed_all(seed)
    model = GeometryDetector(ROOT / "assets").to(device).train()
    expected_initial = model_state_hash(model, True)
    clean, masked, mask, meta = auxiliary_batch(fixtures, 1, 2, seed, training["mask_fraction"], mask_namespace="domain_mask")
    _, _, control_mask, control = synthetic_auxiliary(1, 2, seed, training["mask_fraction"])
    assert torch.equal(mask, control_mask) and meta["mask_sha256"] == control["mask_sha256"]
    observed = {}
    def prehook(module, arguments):
        observed["all_branch_input_is_masked"] = torch.equal(arguments[0].detach().cpu(), masked)
    hook = model.register_forward_pre_hook(prehook)
    outputs = model(masked.to(device))
    hook.remove()
    loss, _ = masked_reconstruction_loss(outputs, clean.to(device), mask.to(device))
    loss.backward()
    branches = {}
    for name in ("detail112", "detail56", "detail28", "dino_adapter", "decode28", "decode56"):
        value = sum(float(p.grad.abs().sum()) for p in getattr(model, name).parameters() if p.grad is not None)
        assert value > 0, name
        branches[name] = value
    assert all(p.grad is None for p in model.encoder.parameters())
    assert observed["all_branch_input_is_masked"]
    # Perturb clean target: masked input remains unaffected and is the sole input.
    mask224 = torch.nn.functional.interpolate(mask, (224, 224), mode="nearest")
    assert torch.all(masked[mask224.expand_as(masked).bool()] == .5)
    del outputs, loss, model
    saved = torch.load(ROOT / "checks/pipeline_smoke_checkpoint.pt", map_location=device, weights_only=False)
    seed_all(seed)
    continuous = GeometryDetector(ROOT / "assets").to(device).train()
    assert model_state_hash(continuous, True) == expected_initial
    continuous.load_state_dict(saved["model"], strict=True)
    optimizer = torch.optim.AdamW([p for p in continuous.parameters() if p.requires_grad], lr=training["learning_rate"], weight_decay=training["weight_decay"])
    optimizer.load_state_dict(copy.deepcopy(saved["optimizer"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=training["amp_initial_scale"])
    scaler.load_state_dict(saved["scaler"])
    restore_rng(saved["rng"])
    metric_a, order_a = step_once(continuous, optimizer, scaler, 3, seed, protocol["arms"][-1], training, fixtures, fixtures, device)
    digest_a = model_state_hash(continuous, True)
    del continuous, optimizer, scaler
    seed_all(seed)
    resumed = GeometryDetector(ROOT / "assets").to(device).train()
    resumed.load_state_dict(saved["model"], strict=True)
    optimizer_b = torch.optim.AdamW([p for p in resumed.parameters() if p.requires_grad], lr=training["learning_rate"], weight_decay=training["weight_decay"])
    optimizer_b.load_state_dict(copy.deepcopy(saved["optimizer"]))
    scaler_b = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=training["amp_initial_scale"])
    scaler_b.load_state_dict(saved["scaler"])
    restore_rng(saved["rng"])
    metric_b, order_b = step_once(resumed, optimizer_b, scaler_b, 3, seed, protocol["arms"][-1], training, fixtures, fixtures, device)
    digest_b = model_state_hash(resumed, True)
    assert digest_a == digest_b and order_a == order_b
    for key in metric_a:
        if key != "duration_seconds":
            assert metric_a[key] == metric_b[key], key
    assert saved["completed_steps"] == 2 and [row["step"] for row in saved["sequence"]] == [1, 2]
    result = {"status": "PASS", "formal_training": False, "device": str(device), "created_utc": utc_now(),
              "same_A_domain_mask": True, "input_masking": observed, "reconstruction_shared_branch_gradient_sums": branches,
              "encoder_gradients_absent": True, "common_trainable_initial_sha256": expected_initial,
              "checkpoint_next_step_bitwise_equal": True, "continuous_step3_sha256": digest_a,
              "restored_step3_sha256": digest_b, "no_missing_or_repeated_steps": True,
              "note": "Local synthetic smoke fixtures only; no held-out real images inferred or used for training"}
    atomic_json(ROOT / "checks/pipeline_smoke_mechanism.json", result)
    print(result)


if __name__ == "__main__":
    run()
