"""Bound four-arm morphology-transfer pilot. No historical-score selection."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from PIL import Image

from data_io import (auxiliary_batch, batch_digest, diagnostic_groups, family_sample,
                     microbatches, records_from_manifest, synthetic_auxiliary, synthetic_batch)
from evaluate import eval_predictions, evaluate_model
from losses import loss_normalizers, masked_reconstruction_loss, supervised_loss
from model import GeometryDetector
from report import build_report
from runtime import (ProcessLock, atomic_checkpoint, atomic_json, create_binding, file_entry,
                     json_bytes, local_path, model_state_hash, read_json, restore_rng,
                     rng_state, seed_all, sha256, utc_now, verify_binding)


ROOT = Path(__file__).absolute().parents[1]
STOP_REQUESTED = False


def stop_requested(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print("Stop requested: finish current optimizer step and save a resumable checkpoint", flush=True)


def validate_protocol(protocol):
    if protocol.get("schema_version") != 1:
        raise ValueError("Unknown protocol version")
    training = protocol["training"]
    if [arm["name"] for arm in protocol["arms"]] != ["G0A0", "G1A0", "G0A1", "G1A1"]:
        raise ValueError("Expected the four pre-registered arms in order")
    for arm in protocol["arms"]:
        if arm["geometry_weight"] != float(arm["name"][1]) or arm["aurora_adaptation"] != (arm["name"][3] == "1"):
            raise ValueError("Arm factors differ from registered names")
    for name in ("steps", "effective_batch", "microbatch", "aux_batch", "aux_every", "checkpoint_every"):
        if not isinstance(training[name], int) or isinstance(training[name], bool) or training[name] <= 0:
            raise ValueError(f"Invalid training {name}")
    if training["effective_batch"] % training["microbatch"]:
        raise ValueError("Microbatch must divide effective batch")
    if protocol["model"]["input_size"] != 224 or training["mask_grid"] != 14:
        raise ValueError("Only the registered 224 input and 14-grid masks are implemented")
    if training["num_workers"] != 0:
        raise ValueError("Stateless single-process loading is required in this pilot")
    return protocol


def manifest_paths(protocol):
    return protocol["data"].get("manifests", {"external": "data/external_manifest.json", "aurora": "data/aurora_manifest.json",
                                               "diagnostic": "data/diagnostic_manifest.json"})


def input_records(root, protocol):
    paths = manifest_paths(protocol)
    external = records_from_manifest(root, paths["external"])
    counts = {}
    for row in external:
        domain = row.get("domain", row.get("source_domain", row.get("dataset")))
        counts[domain] = counts.get(domain, 0) + 1
    if set(counts) != set(protocol["training"]["common_public_domains"]) or min(counts.values()) <= 0:
        raise ValueError(f"External reconstruction inputs must cover both signed public domains: {counts}")
    if any(row.get("training_eligible") is False for row in external):
        raise ValueError("External manifest contains a rejected training input")
    aurora = records_from_manifest(root, paths["aurora"])
    return external, aurora


def autocast(device, enabled):
    return torch.autocast(device_type=device.type, enabled=enabled and device.type == "cuda", dtype=torch.float16)


def step_once(model, optimizer, scaler, step, seed, arm, training, external, aurora, device):
    start = time.perf_counter()
    full = synthetic_batch(step, training["effective_batch"], seed)
    full["loss_normalizers"] = loss_normalizers(full, geometry_weight=arm["geometry_weight"])
    entry = {"step": step, "detection_batch_sha256": batch_digest(full),
             "raw_indices": [row["raw_index"] for row in full["meta"]],
             "synthetic_seeds": [row["seed"] for row in full["meta"]],
             "object_count": sum(len(boxes) for boxes in full["boxes"])}
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    metrics = {key: 0. for key in ("center", "wh", "offset", "curve", "tangent")}
    for micro in microbatches(full, training["microbatch"], device):
        with autocast(device, training["amp"]):
            loss, values = supervised_loss(model(micro["image"]), micro, arm["geometry_weight"])
        scaler.scale(loss).backward()
        total += float(loss.detach())
        for key in metrics:
            metrics[key] += values[key]
    if step % training["aux_every"] == 0:
        auxiliary_index = step // training["aux_every"]
        common = auxiliary_batch(external, auxiliary_index, training["aux_batch"], seed, training["mask_fraction"],
                                 sampling_namespace="common_public_sampling", mask_namespace="common_public_mask")
        domain = (auxiliary_batch(aurora, auxiliary_index, training["aux_batch"], seed, training["mask_fraction"],
                                  sampling_namespace="domain_sampling", mask_namespace="domain_mask")
                  if arm["aurora_adaptation"] else synthetic_auxiliary(auxiliary_index, training["aux_batch"], seed, training["mask_fraction"]))
        for kind, values, weight in (("common_public", common, training["common_public_reconstruction_weight"]),
                                     ("domain", domain, training["domain_reconstruction_weight"])):
            clean, masked, mask56, info = values
            denominator = float(mask56.sum())
            reconstruction_total = 0.
            for offset in range(0, len(clean), training["microbatch"]):
                section = slice(offset, offset + training["microbatch"])
                with autocast(device, training["amp"]):
                    # The clean tensor is only a target. Both input branches see masked RGB.
                    outputs = model(masked[section].to(device))
                    loss, _ = masked_reconstruction_loss(outputs, clean[section].to(device), mask56[section].to(device), denominator)
                    scaled_loss = loss * weight
                scaler.scale(scaled_loss).backward()
                reconstruction_total += float(loss.detach())
                total += float(scaled_loss.detach())
            metrics[f"{kind}_reconstruction"] = reconstruction_total
            entry[kind] = info
    if not math.isfinite(total):
        raise FloatingPointError("Nonfinite optimizer-step objective")
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], training["gradient_clip"], error_if_nonfinite=True)
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < scale_before:
        raise FloatingPointError("AMP overflow skipped the optimizer update; refusing to count this as a completed step")
    metrics.update(loss=total, grad_norm=float(norm), duration_seconds=time.perf_counter() - start)
    return metrics, entry


def update_summary(root, protocol):
    runs = []
    for arm in protocol["arms"]:
        path = root / f"results/training/screen/{arm['name']}/seed_{protocol['seed']}/run_status.json"
        if path.exists():
            runs.append(read_json(path))
    atomic_json(root / "results/training_summary.json", {"stage": "screen", "runs": runs})


def checkpoint_value(model, optimizer, scaler, arm, seed, step, binding_sha, initial_sha, history, sequence):
    return {"schema_version": 1, "arm": arm["name"], "seed": seed, "completed_steps": step,
            "binding_sha256": binding_sha, "initial_trainable_sha256": initial_sha,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "rng": rng_state(), "history": history, "sequence": sequence,
            "trainable_state_sha256": model_state_hash(model, True), "created_utc": utc_now()}


def train_arm(root, protocol, arm, external, aurora, device, binding_sha):
    training, seed = protocol["training"], protocol["seed"]
    folder = root / f"results/training/screen/{arm['name']}/seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    status_path, checkpoint_path, final_path = (folder / name for name in ("run_status.json", "last.pt", "final.pt"))
    if final_path.exists():
        prior = read_json(status_path)
        if prior["status"] != "complete" or prior["final_sha256"] != sha256(final_path) or prior["binding_sha256"] != binding_sha:
            raise RuntimeError("Final artifact exists without matching completed status; investigation required")
        return True
    seed_all(seed, training["deterministic"])
    model = GeometryDetector(root / "assets").to(device).train()
    initial_sha = model_state_hash(model, True)
    initialization_path = root / f"results/initialization_seed_{seed}.json"
    initialization = {"seed": seed, "trainable_state_sha256": initial_sha, "encoder_weights_sha256": protocol["model"]["encoder_weights_sha256"],
                      "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    if initialization_path.exists():
        if read_json(initialization_path) != initialization:
            raise RuntimeError("Arms do not share the same trainable initialization")
    else:
        atomic_json(initialization_path, initialization)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=training["learning_rate"], weight_decay=training["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=training["amp"] and device.type == "cuda", init_scale=training["amp_initial_scale"])
    completed, history, sequence = 0, [], []
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if saved["binding_sha256"] != binding_sha or saved["arm"] != arm["name"] or saved["seed"] != seed or saved["initial_trainable_sha256"] != initial_sha:
            raise RuntimeError("Checkpoint signature or pairing mismatch")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        completed, history, sequence = saved["completed_steps"], saved["history"], saved["sequence"]
        if [row["step"] for row in sequence] != list(range(1, completed + 1)):
            raise RuntimeError("Checkpoint sequence has missing or duplicated optimizer steps")
        if model_state_hash(model, True) != saved["trainable_state_sha256"]:
            raise RuntimeError("Checkpoint trainable-state digest mismatch")
        restore_rng(saved["rng"])
    status = {"arm": arm["name"], "seed": seed, "stage": "screen", "status": "running", "planned_steps": training["steps"],
              "completed_steps": completed, "planned_epochs": None, "completed_epochs": None,
              "binding_sha256": binding_sha, "initial_trainable_sha256": initial_sha,
              "geometry_weight": arm["geometry_weight"], "aurora_adaptation": arm["aurora_adaptation"],
              "started_or_resumed_utc": utc_now(), "history": history}
    atomic_json(status_path, status)
    for step in range(completed + 1, training["steps"] + 1):
        metrics, entry = step_once(model, optimizer, scaler, step, seed, arm, training, external, aurora, device)
        history.append({"step": step, **metrics})
        sequence.append(entry)
        completed = step
        if step % training["checkpoint_every"] == 0 or step == training["steps"] or STOP_REQUESTED:
            atomic_checkpoint(checkpoint_path, checkpoint_value(model, optimizer, scaler, arm, seed, step, binding_sha, initial_sha, history, sequence))
            status.update(completed_steps=step, updated_utc=utc_now(), status="paused" if STOP_REQUESTED else "running", history=history)
            atomic_json(status_path, status)
            atomic_json(folder / "history.json", history)
            atomic_json(folder / "sample_sequence.json", sequence)
            update_summary(root, protocol)
            atomic_json(root / "results/pipeline_status.json", {"status": status["status"], "stage": "screen_training", "arm": arm["name"],
                                                               "completed_steps": step, "planned_steps": training["steps"], "updated_utc": utc_now()})
            print(json.dumps({"arm": arm["name"], "step": step, **metrics}, allow_nan=False), flush=True)
        if STOP_REQUESTED:
            return False
    # The primary final is an exact copy of the completed resumable state.
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    atomic_checkpoint(final_path, saved)
    reloaded = torch.load(final_path, map_location=device, weights_only=False)
    model.load_state_dict(reloaded["model"], strict=True)
    if model_state_hash(model, True) != saved["trainable_state_sha256"]:
        raise RuntimeError("Final strict-reload digest mismatch")
    status.update(status="complete", completed_steps=completed, completed_utc=utc_now(), final_sha256=sha256(final_path),
                  final_path=str(final_path), strict_reload=True, history=history,
                  sample_sequence_sha256=sha256(folder / "sample_sequence.json"),
                  final_trainable_state_sha256=saved["trainable_state_sha256"], primary_checkpoint="final_step1500", best_checkpoint=None)
    atomic_json(status_path, status)
    update_summary(root, protocol)
    build_report(root)
    del model, optimizer, scaler, saved, reloaded
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return True


def heldout_records(root, protocol, split, count):
    directory = root / "results/synthetic_evaluation" / split
    directory.mkdir(parents=True, exist_ok=True)
    records, metadata = [], []
    for logical_index in range(count):
        sample = family_sample(logical_index, split, protocol["seed"], "arch_spiral")
        image_path = directory / f"{logical_index:05d}.png"
        # Deterministic, lossless evaluation inputs; leave prior bytes untouched.
        array = np.round(np.moveaxis(sample["image"], 0, -1) * 255).astype(np.uint8)
        if image_path.exists():
            with Image.open(image_path) as image:
                if not np.array_equal(np.asarray(image), array):
                    raise RuntimeError("Existing held-out synthetic image differs from generator")
        else:
            temporary = image_path.with_suffix(".tmp.png")
            Image.fromarray(array).save(temporary)
            os.replace(temporary, image_path)
        boxes = sample["boxes"].tolist()
        records.append({"path": str(image_path), "id": f"{split}_{logical_index:05d}", "sha256": sha256(image_path),
                        "bytes": image_path.stat().st_size, "width": 224, "height": 224, "boxes": boxes,
                        "negative_group": "synthetic_non_target" if not boxes else False})
        metadata.append(sample["meta"])
    manifest = {"split": split, "target_family": "arch_spiral", "records": records, "generator_metadata": metadata}
    path = directory / "manifest.json"
    if path.exists() and read_json(path) != manifest:
        raise RuntimeError("Held-out manifest changed")
    atomic_json(path, manifest)
    return records


def filter_evaluation(base, threshold):
    value = copy.deepcopy(base)
    value["settings"]["score_threshold"] = threshold
    for row in value["per_image"]:
        row["predictions"] = [pred for pred in row["predictions"] if pred["score"] >= threshold]
        if row["evaluated"]:
            row["metrics"] = eval_predictions([row["predictions"]], [row["boxes"]], value["settings"]["iou_threshold"])["per_image"][0]
    labeled = [row for row in value["per_image"] if row["evaluated"]]
    aggregate = eval_predictions([row["predictions"] for row in labeled], [row["boxes"] for row in labeled], value["settings"]["iou_threshold"])
    aggregate.pop("per_image")
    for key in ("input_image_count", "evaluated_image_count", "unannotated_image_count", "positive_image_count", "negative_image_count"):
        aggregate[key] = base["aggregate"][key]
    negatives = [row for row in labeled if row["annotation_kind"] == "explicit_negative_group"]
    aggregate["false_positives_per_negative_image"] = sum(len(row["predictions"]) for row in negatives) / len(negatives) if negatives else None
    value["aggregate"] = aggregate
    return value


def evaluate_all(root, protocol, device, binding_sha):
    inference, data = protocol["inference"], protocol["data"]
    validation = heldout_records(root, protocol, data["synthetic_validation_split"], data["synthetic_validation_samples"])
    test = heldout_records(root, protocol, data["synthetic_test_split"], data["synthetic_test_samples"])
    diagnostics = diagnostic_groups(root, manifest_paths(protocol)["diagnostic"])
    groups = [("synthetic", "validation", validation), ("synthetic", "test_locked", test)]
    groups.extend(("aurora_negative" if all(row.get("negative_group") for row in records) else "aurora_diagnostic", name, records)
                  for name, records in diagnostics.items())
    locked = {arm["name"]: read_json(root / f"results/training/screen/{arm['name']}/seed_{protocol['seed']}/run_status.json")["final_sha256"]
              for arm in protocol["arms"]}
    lock = {"binding_sha256": binding_sha, "final_checkpoints": locked, "rule": "All final weights locked before historical diagnostic inference"}
    lock_path = root / "results/screen_model_lock.json"
    if lock_path.exists() and read_json(lock_path) != lock:
        raise RuntimeError("Screen model lock changed")
    atomic_json(lock_path, lock)
    for arm in protocol["arms"]:
        path = root / f"results/training/screen/{arm['name']}/seed_{protocol['seed']}/final.pt"
        saved = torch.load(path, map_location=device, weights_only=False)
        if sha256(path) != locked[arm["name"]] or saved["binding_sha256"] != binding_sha:
            raise RuntimeError("Final checkpoint changed before evaluation")
        model = GeometryDetector(root / "assets").to(device)
        model.load_state_dict(saved["model"], strict=True)
        for domain, group, records in groups:
            atomic_json(root / "results/pipeline_status.json", {"status": "running", "stage": "fixed_final_evaluation", "arm": arm["name"], "group": group, "updated_utc": utc_now()})
            thresholds = inference["descriptive_thresholds"]
            base = evaluate_model(model, records, device, batch_size=protocol["training"]["microbatch"], score_threshold=min(thresholds),
                                  iou_threshold=inference["iou_threshold"], topk=inference["topk"], nms_iou=inference["nms_iou"])
            for threshold in thresholds:
                result = filter_evaluation(base, threshold)
                result.update(arm=arm["name"], seed=protocol["seed"], stage="screen", domain=domain, group=group,
                              checkpoint_sha256=locked[arm["name"]], binding_sha256=binding_sha)
                output = root / f"results/evaluation/{arm['name']}_{group}_t{threshold:.1f}.json"
                atomic_json(output, result)
            build_report(root)
        del model, saved
        if device.type == "cuda":
            torch.cuda.empty_cache()


def selection(root, protocol):
    primary = protocol["inference"]["score_threshold"]
    candidate_name, reference_name = protocol["selection"]["primary_candidate"], protocol["selection"]["reference"]
    candidate = read_json(root / f"results/evaluation/{candidate_name}_validation_t{primary:.1f}.json")["aggregate"]
    reference = read_json(root / f"results/evaluation/{reference_name}_validation_t{primary:.1f}.json")["aggregate"]
    gain = candidate["f1"] - reference["f1"]
    fp_increase = candidate["false_positives_per_negative_image"] - reference["false_positives_per_negative_image"]
    qualifies = gain >= protocol["selection"]["minimum_absolute_f1_gain"] and fp_increase <= protocol["selection"]["maximum_negative_fp_per_image_increase"]
    decision = {"created_utc": utc_now(), "candidate": candidate_name, "reference": reference_name,
                "decision_data": "held-out synthetic validation only", "absolute_f1_gain": gain,
                "negative_fp_per_image_increase": fp_increase, "numerical_thresholds_pass": qualifies,
                "qualified": False, "status": "pending_independent_must_pass_checks", "confirmation_launched": False,
                "note": "Numerical thresholds alone do not pass independent mechanism/P2 gates; no automatic confirmation launch"}
    atomic_json(root / "results/selection.json", decision)


def smoke(root, device, protocol):
    training = copy.deepcopy(protocol["training"])
    training.update(steps=2, effective_batch=2, microbatch=1, aux_batch=2)
    torch.set_num_threads(training.get("torch_threads", 4))
    seed_all(protocol["seed"])
    model = GeometryDetector(root / "assets").to(device).train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=training["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=training["amp"] and device.type == "cuda", init_scale=training["amp_initial_scale"])
    # Smoke uses local synthetic-only fixtures when real manifests are not ready.
    fixture_folder = root / "checks/pipeline_smoke_inputs"
    fixture_folder.mkdir(parents=True, exist_ok=True)
    fixtures = []
    for index in range(2):
        sample = family_sample(index, "smoke_fixture", protocol["seed"], "log_spiral")
        path = fixture_folder / f"{index}.png"
        Image.fromarray(np.round(np.moveaxis(sample["image"], 0, -1) * 255).astype(np.uint8)).save(path)
        fixtures.append({"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size})
    initial = model_state_hash(model, True)
    encoder_initial = model_state_hash(model.encoder)
    records = []
    for step in (1, 2):
        metrics, order = step_once(model, optimizer, scaler, step, protocol["seed"], protocol["arms"][-1], training, fixtures, fixtures, device)
        records.append({"step": step, "metrics": metrics, "sampling": order})
    checkpoint_path = root / "checks/pipeline_smoke_checkpoint.pt"
    saved = checkpoint_value(model, optimizer, scaler, protocol["arms"][-1], protocol["seed"], 2, "SMOKE_NOT_FORMAL", initial, records, [row["sampling"] for row in records])
    atomic_checkpoint(checkpoint_path, saved)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False)["model"], strict=True)
    result = {"status": "PASS", "formal_training": False, "device": str(device), "completed_optimizer_steps": 2,
              "initial_trainable_sha256": initial, "final_trainable_sha256": model_state_hash(model, True),
              "encoder_unchanged": model_state_hash(model.encoder) == encoder_initial,
              "strict_reload": True, "checkpoint_sha256": sha256(checkpoint_path), "history": records, "created_utc": utc_now()}
    if not result["encoder_unchanged"] or result["initial_trainable_sha256"] == result["final_trainable_sha256"]:
        raise RuntimeError("Frozen encoder or trainable update failed")
    atomic_json(root / "checks/pipeline_smoke.json", result)
    print(json.dumps({key: result[key] for key in ("status", "device", "completed_optimizer_steps", "encoder_unchanged", "strict_reload")}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--bind", action="store_true")
    action.add_argument("--run", action="store_true")
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    root = args.root.absolute()
    protocol = validate_protocol(read_json(root / "protocol.json"))
    device = torch.device(args.device)
    torch.set_num_threads(protocol["training"].get("torch_threads", 4))
    if args.smoke:
        try:
            smoke(root, device, protocol)
        except Exception as exc:
            atomic_json(root / f"checks/pipeline_smoke_failures/failure-{time.time_ns()}.json",
                        {"created_utc": utc_now(), "error": str(exc), "traceback": traceback.format_exc(), "formal_training": False})
            raise
        return
    if args.bind:
        binding = create_binding(root, protocol)
        print(json.dumps({"status": "bound", "files": len(binding["files"]), "binding_sha256": sha256(root / "results/binding.json")}))
        return
    _, binding_sha = verify_binding(root)
    if args.verify:
        print(json.dumps({"status": "PASS", "binding_sha256": binding_sha}))
        return
    if device.type != "cuda":
        raise RuntimeError("Formal pilot requires explicit CUDA availability; CPU is smoke-only")
    signal.signal(signal.SIGINT, stop_requested)
    signal.signal(signal.SIGTERM, stop_requested)
    try:
        with ProcessLock(root) as lock:
            atomic_json(root / "process.json", {**lock.identity, "binding_sha256": binding_sha})
            external, aurora = input_records(root, protocol)
            for arm in protocol["arms"]:
                if not train_arm(root, protocol, arm, external, aurora, device, binding_sha):
                    return
            verify_binding(root)
            evaluate_all(root, protocol, device, binding_sha)
            selection(root, protocol)
            atomic_json(root / "results/pipeline_status.json", {"status": "computations_complete_pending_independent_P2", "stage": "screen_complete",
                                                               "binding_sha256": binding_sha, "updated_utc": utc_now(), "confirmation_launched": False})
            build_report(root)
    except Exception as exc:
        errors = root / "results/errors"
        errors.mkdir(exist_ok=True)
        record = {"created_utc": utc_now(), "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc(), "pid": os.getpid()}
        atomic_json(errors / f"failure-{time.time_ns()}.json", record)
        atomic_json(root / "results/pipeline_status.json", {"status": "failed", **record})
        raise


if __name__ == "__main__":
    main()
