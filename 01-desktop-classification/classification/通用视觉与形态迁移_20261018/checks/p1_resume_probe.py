"""Independent bounded P1 probe: four optimizer updates, never formal CLI."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import sys
from pathlib import Path
ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import copy, json, math, time, traceback
from collections import Counter
import numpy as np
import torch
from runtime import (read_json, sha256, seed_all, model_state_hash, rng_state,
                     restore_rng, atomic_checkpoint, atomic_json)
from run_experiment import validate_protocol, input_records, step_once, checkpoint_value
from data_io import auxiliary_batch, synthetic_auxiliary, synthetic_batch, batch_digest
from model import GeometryDetector
from losses import masked_reconstruction_loss

OUT = ROOT / "checks/p1_resume_probe.json"
result = {"status": "RUNNING", "formal_training": False, "optimizer_updates": 0,
          "command": f'"{sys.executable}" -B "{__file__}"', "steps": []}
def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False, allow_nan=False), flush=True)
def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    return a == b
def cpu_copy(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list): return [cpu_copy(v) for v in value]
    if isinstance(value, tuple): return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)
try:
    paths = ["protocol.json", "code/run_experiment.py", "code/data_io.py", "code/model.py",
             "code/losses.py", "code/runtime.py", "code/evaluate.py", "code/synthetic.py",
             "data/external_manifest.json", "data/aurora_manifest.json", "data/diagnostic_manifest.json",
             "checks/pipeline_smoke_mechanism.json", "review/m1_acceptance.json"]
    result["input_sha256"] = {p: sha256(ROOT / p) for p in paths}
    p = validate_protocol(read_json(ROOT / "protocol.json")); t = p["training"]; seed = p["seed"]
    assert (t["effective_batch"], t["microbatch"], t["aux_batch"], t["aux_every"]) == (4, 2, 2, 2)
    torch.set_num_threads(t["torch_threads"])
    assert torch.cuda.is_available(), "P1 fullbatch acceptance requires available GPU"
    device = torch.device("cuda")
    result["device"] = torch.cuda.get_device_name(0)
    external, aurora = input_records(ROOT, p)
    arm = next(a for a in p["arms"] if a["name"] == "G1A1")
    seed_all(seed, t["deterministic"])
    model0 = GeometryDetector(ROOT / "assets").train()
    initial = model_state_hash(model0, True)
    keys0 = {k: tuple(v.shape) for k, v in model0.state_dict().items()}
    del model0
    seed_all(seed, t["deterministic"])
    model = GeometryDetector(ROOT / "assets").to(device).train()
    assert initial == model_state_hash(model, True)
    assert keys0 == {k: tuple(v.shape) for k, v in model.state_dict().items()}
    result["common_G0_G1_initial_sha256"] = initial
    encoder_before = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=t["learning_rate"], weight_decay=t["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"], init_scale=t["amp_initial_scale"])
    history, sequence = [], []
    emit("begin_fullbatch", device=result["device"], effective_batch=4, microbatch=2)
    for step in (1, 2):
        metrics, entry = step_once(model, optimizer, scaler, step, seed, arm, t, external, aurora, device)
        result["optimizer_updates"] += 1
        history.append({"step": step, **metrics}); sequence.append(entry)
        result["steps"].append({"step": step, "metrics": metrics, "sequence": entry})
        emit("step", step=step, **metrics)
    assert "common_public" in sequence[1] and "domain" in sequence[1]
    checkpoint = ROOT / "checks/p1_resume_step2.pt"
    atomic_checkpoint(checkpoint, checkpoint_value(model, optimizer, scaler, arm, seed, 2, "independent-P1-nonformal", initial, history, sequence))
    result["checkpoint_sha256"] = sha256(checkpoint)
    baseline_metrics, baseline_entry = step_once(model, optimizer, scaler, 3, seed, arm, t, external, aurora, device)
    result["optimizer_updates"] += 1
    baseline = cpu_copy({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "rng": rng_state()})
    baseline_sha = model_state_hash(model, True)
    emit("baseline_nextstep", loss=baseline_metrics["loss"], sha256=baseline_sha)
    del model, optimizer, scaler
    torch.cuda.empty_cache()
    model = GeometryDetector(ROOT / "assets").to(device).train()
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=t["learning_rate"], weight_decay=t["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"], init_scale=t["amp_initial_scale"])
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    strict = model.load_state_dict(saved["model"], strict=True)
    assert not strict.missing_keys and not strict.unexpected_keys
    optimizer.load_state_dict(saved["optimizer"]); scaler.load_state_dict(saved["scaler"]); restore_rng(saved["rng"])
    assert saved["completed_steps"] == 2 and [x["step"] for x in saved["sequence"]] == [1, 2]
    assert model_state_hash(model, True) == saved["trainable_state_sha256"]
    resumed_metrics, resumed_entry = step_once(model, optimizer, scaler, 3, seed, arm, t, external, aurora, device)
    result["optimizer_updates"] += 1
    compare = {k: equal(baseline[k], v) for k, v in {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "rng": rng_state()}.items()}
    compare["sequence"] = equal(baseline_entry, resumed_entry)
    compare["metrics_except_walltime"] = {k:v for k,v in baseline_metrics.items() if k != "duration_seconds"} == {k:v for k,v in resumed_metrics.items() if k != "duration_seconds"}
    result["resume"] = {"strict_reload": True, "bitwise_equal": compare, "continuous_step3_sha256": baseline_sha, "restored_step3_sha256": model_state_hash(model, True), "continuous_loss": baseline_metrics["loss"], "restored_loss": resumed_metrics["loss"]}
    assert all(compare.values()), compare
    emit("resume_equal", **compare)
    # One reconstruction backward observes actual real A1 masked input and gradients.
    model.zero_grad(set_to_none=True)
    clean, masked, mask56, info = auxiliary_batch(aurora, 1, 2, seed, t["mask_fraction"], "domain_sampling", "domain_mask")
    seen = {}
    h1 = model.detail112.register_forward_pre_hook(lambda module, args: seen.update(detail=args[0].detach().cpu().clone()))
    h2 = model.encoder.patch_embed.register_forward_pre_hook(lambda module, args: seen.update(dino=args[0].detach().cpu().clone()))
    outputs = model(masked.to(device))
    reconstruction, _ = masked_reconstruction_loss(outputs, clean.to(device), mask56.to(device))
    reconstruction.backward(); h1.remove(); h2.remove()
    result["mask_before_branches"] = {"detail": torch.equal(seen["detail"], masked), "dino": torch.equal(seen["dino"], ((masked.to(device) - model.imagenet_mean) / model.imagenet_std).cpu())}
    gradients = {name: sum(float(v.grad.detach().abs().sum()) for v in getattr(model, name).parameters() if v.grad is not None) for name in ("detail112", "detail56", "detail28", "dino_adapter", "decode28", "decode56")}
    result["A1_reconstruction_shared_gradient_l1"] = gradients
    assert all(math.isfinite(v) and v > 0 for v in gradients.values())
    assert all(result["mask_before_branches"].values())
    result["encoder_bitwise_unchanged"] = equal(encoder_before, model.encoder.state_dict())
    result["encoder_no_grad"] = all(v.grad is None and not v.requires_grad for v in model.encoder.parameters())
    assert result["encoder_bitwise_unchanged"] and result["encoder_no_grad"]
    result["input_sha256_unchanged"] = all(sha256(ROOT / k) == v for k,v in result["input_sha256"].items())
    assert result["input_sha256_unchanged"]
    result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    result["status"] = "PASS"
    result["exitcode"] = 0
    atomic_json(OUT, result)
    emit("PASS", optimizer_updates=result["optimizer_updates"], peak_cuda_allocated_bytes=result["peak_cuda_allocated_bytes"])
except BaseException as exc:
    result.update(status="FAIL", exitcode=1, error=repr(exc), traceback=traceback.format_exc())
    atomic_json(OUT, result)
    emit("FAIL", error=repr(exc), optimizer_updates=result["optimizer_updates"])
    raise
