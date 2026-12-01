"""Paired, bounded real-image adaptation of two pinned A0 source detectors.

Only named human-reviewed boxes enter formal training.  The first bridge uses
no augmentation and no real curve/tangent loss (not implemented).  Its 600
optimizer updates are not epochs.  Synthetic smoke checks make no transfer claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import traceback
import uuid
from pathlib import Path

# Official DINO sources and all prior experiment assets remain read-only even
# when a future caller forgets Python's -B switch.
sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from PIL import Image
import torch
from scipy.optimize import linear_sum_assignment

import bridge_common as common

ROOT = common.ROOT
sys.path.insert(0, str(ROOT))
from snapshots.model import GeometryDetector, decode_detections
from snapshots.losses import detection_targets, loss_normalizers, supervised_loss
from snapshots.runtime import (ProcessLock, atomic_checkpoint, atomic_json, model_state_hash,
                               read_json, restore_rng, rng_state, seed_all, sha256, utc_now)

SOURCE_SHA = {
    "box_pretrained": "e599f432048402d6bd7dc1c838d44e7ec59628cd4bba91fa4fb012d579f521e9",
    "geometry_pretrained": "79e8d0e3460b8ca77fce9103a743bceb391b6456a19c8e4dde4eaae3f8115b6a",
}
PREPROCESS = "PIL RGB; direct bilinear resize to 224x224; [0,1]; no augmentation"


def digest_object(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def validate_protocol(protocol):
    arms = protocol["arms"]
    if len(arms) != 2 or {a["name"] for a in arms} != set(SOURCE_SHA):
        raise RuntimeError("Exactly the two predeclared box/geometry A0 arms are required")
    for arm in arms:
        if arm["sha256"] != SOURCE_SHA[arm["name"]]:
            raise RuntimeError("A source checkpoint differs from the fixed A0 contrast")
        if sha256(arm["checkpoint"]) != arm["sha256"]:
            raise RuntimeError("Source checkpoint hash mismatch")
    training = protocol["training"]
    for field in ("steps", "effective_batch", "microbatch", "checkpoint_every"):
        if type(training[field]) is not int or training[field] < 1:
            raise ValueError(field + " must be a positive integer")
    if type(training["seed"]) is not int or training["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if training["microbatch"] > training["effective_batch"]:
        raise ValueError("microbatch cannot exceed effective_batch")
    if not math.isfinite(training["learning_rate"]) or training["learning_rate"] <= 0:
        raise ValueError("learning_rate must be finite and positive")
    for field in ("score_threshold", "nms_iou", "iou_threshold"):
        if not 0 <= protocol["inference"][field] <= 1:
            raise ValueError(field + " must lie in [0,1]")
    if training.get("new_real_curve_loss", False):
        raise RuntimeError("Real curve supervision is not implemented; refusing to invent targets")


def scale_boxes(boxes, width, height, inverse=False):
    """Continuous xyxy; direct anisotropic resize, without padding or +1 area."""
    if width <= 0 or height <= 0:
        raise ValueError("Positive original dimensions required")
    array = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite boxes")
    factor = np.array([width, height, width, height], np.float64) / 224.
    result = array * factor if inverse else array / factor
    limit = np.array([width, height, width, height]) if inverse else np.full(4, 224.)
    return np.clip(result, 0., limit).tolist()


def original_predictions(predictions, width, height):
    boxes = scale_boxes([[p[k] for k in ("x1", "y1", "x2", "y2")]
                         for p in predictions], width, height, inverse=True)
    return [dict(zip(("x1", "y1", "x2", "y2"), b), score=float(p["score"]))
            for p, b in zip(predictions, boxes)]


def iou_matrix(predicted, truth):
    a = np.asarray(predicted, np.float64).reshape(-1, 4)
    b = np.asarray(truth, np.float64).reshape(-1, 4)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite IoU inputs")
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=2)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1e-12)


def match_one_to_one(predictions, boxes, threshold=.5):
    """Maximum valid cardinality, then maximum IoU; strict IoU > threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("IoU threshold outside [0,1]")
    predicted = [[p[k] for k in ("x1", "y1", "x2", "y2")] for p in predictions]
    overlaps = iou_matrix(predicted, boxes)
    npred, ngt = overlaps.shape
    matches = []
    if npred and ngt:
        # Dummy rows/columns permit unmatched objects.  A single extra valid
        # pair outweighs the complete possible IoU sum of any assignment.
        reward = np.zeros((npred + ngt, npred + ngt), np.float64)
        reward[:npred, :ngt] = np.where(overlaps > threshold,
                                                       min(npred, ngt) + 1. + overlaps, -1.)
        rr, cc = linear_sum_assignment(reward, maximize=True)
        matches = [{"prediction_index": int(i), "gt_index": int(j), "iou": float(overlaps[i, j])}
                   for i, j in zip(rr, cc) if i < npred and j < ngt and overlaps[i, j] > threshold]
    used_p = {m["prediction_index"] for m in matches}
    used_g = {m["gt_index"] for m in matches}
    return {"tp": len(matches), "fp": npred - len(matches), "fn": ngt - len(matches),
            "gt_count": ngt, "matches": matches,
            "fp_prediction_indices": [i for i in range(npred) if i not in used_p],
            "fn_gt_indices": [i for i in range(ngt) if i not in used_g],
            "iou_matrix": overlaps.tolist()}


def pooled_metrics(rows):
    tp, fp, fn, gt = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "gt_count"))
    return {"tp": tp, "fp": fp, "fn": fn, "gt_count": gt,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / gt if gt else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if gt else None,
            "f1_definition": "pooled counts; F1 is null for GT-negative-only sets"}


def gt_region_scores(probability, boxes, width, height):
    """Absolute sigmoid score at 56-grid centres inside GT, max and mean.

    A subcell box containing no grid centre uses its centre's containing cell;
    this fallback is disclosed per GT. No score normalization or GT-fed inference.
    """
    probability = np.asarray(probability, np.float64)
    if probability.shape != (56, 56) or not np.isfinite(probability).all():
        raise ValueError("Expected a finite 56x56 centre probability map")
    if (probability < 0).any() or (probability > 1).any():
        raise ValueError("Probability outside [0,1]")
    if width <= 0 or height <= 0:
        raise ValueError("Positive original dimensions required")
    x = (np.arange(56) + .5) * width / 56.
    y = (np.arange(56) + .5) * height / 56.
    result = []
    for box in boxes:
        x1, y1, x2, y2 = map(float, box)
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Invalid original GT box")
        mask = ((x >= x1) & (x < x2))[None, :] & ((y >= y1) & (y < y2))[:, None]
        values = probability[mask]
        fallback = not bool(values.size)
        if fallback:
            ix = min(55, int((x1 + x2) / 2 * 56 / width))
            iy = min(55, int((y1 + y2) / 2 * 56 / height))
            values = probability[iy:iy+1, ix:ix+1].ravel()
        result.append({"max_score": float(values.max()), "mean_score": float(values.mean()),
                       "sampled_cells": int(values.size), "subcell_center_fallback": fallback})
    return result


def sample_indices(seed, step, count, batch_size):
    if step < 1 or count < 1 or batch_size < 1:
        raise ValueError("Invalid deterministic sampling request")
    return np.random.default_rng(np.random.SeedSequence([seed, step, 9173])).choice(
        count, size=batch_size, replace=count < batch_size).tolist()


def batch_records(records, seed, step, batch_size):
    return [records[i] for i in sample_indices(seed, step, len(records), batch_size)]


def record_image(record):
    path = Path(record["path"])
    if sha256(path) != record["sha256"]:
        raise RuntimeError("Input image changed: " + str(path))
    with Image.open(path) as image:
        if image.size != (record["width"], record["height"]):
            raise RuntimeError("Input dimensions differ from reviewed candidate")
        image = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        array = np.asarray(image, np.float32) / 255.
    return torch.from_numpy(np.moveaxis(array, -1, 0).copy())


def make_batch(records):
    boxes = [scale_boxes(r["boxes"], r["width"], r["height"]) for r in records]
    # Check representability before performing any model/optimizer update.
    detection_targets(boxes)
    size = len(records)
    return {"image": torch.stack([record_image(r) for r in records]), "boxes": boxes,
            "curve": torch.zeros(size, 1, 56, 56),
            "tangent": torch.zeros(size, 2, 56, 56),
            "tangent_valid": torch.zeros(size, 1, 56, 56)}


def update_once(model, optimizer, batch, microbatch, device):
    normalizers = loss_normalizers(batch, geometry_weight=0.)
    optimizer.zero_grad(set_to_none=True)
    model.train()
    aggregate = {}
    for start in range(0, len(batch["image"]), microbatch):
        end = min(len(batch["image"]), start + microbatch)
        piece = {key: value[start:end] for key, value in batch.items()}
        piece["loss_normalizers"] = normalizers
        output = model(piece["image"].to(device))
        loss, metrics = supervised_loss(output, piece, geometry_weight=0.)
        loss.backward()
        for key, value in metrics.items():
            aggregate[key] = aggregate.get(key, 0.) + value
    if not all(p.grad is None or torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad):
        raise FloatingPointError("Nonfinite gradients; optimizer update refused")
    optimizer.step()
    if any(p.grad is not None for p in model.encoder.parameters()):
        raise RuntimeError("Frozen DINO encoder received gradients")
    return aggregate


def bound_file(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def binding_payload(protocol, sources, dataset, device):
    # Freeze actual dependencies; status JSON and annotation-service request logs
    # are intentionally excluded because they are not training inputs.
    paths = {ROOT / "protocol.json", ROOT / "source_binding.json",
             ROOT / "data/candidates.json", ROOT / "data/annotations.json"}
    for directory, pattern in (("code", "*.py"), ("snapshots", "*.py"), ("web", "*")):
        paths.update(p for p in (ROOT / directory).rglob(pattern) if p.is_file()
                     and "__pycache__" not in p.parts)
    receipt = ROOT / "review/engine_acceptance.json"
    if receipt.exists():
        paths.add(receipt)
    for field in ("annotations_path", "candidates_path"):
        if dataset["readiness"].get(field):
            paths.add(Path(dataset["readiness"][field]))
    inputs = []
    records = {}
    for split in ("train", "dev", "test"):
        records[split] = dataset[split]
        for row in dataset[split]:
            entry = bound_file(row["path"])
            if entry["sha256"] != row["sha256"]:
                raise RuntimeError("Reviewed input signature mismatch")
            inputs.append({"split": split, "id": row["id"], **entry})
    return {"schema_version": 1, "project_root": str(ROOT), "protocol": protocol,
            "source_binding_sha256": sources["binding_sha256"],
            "files": [bound_file(p) for p in sorted(paths, key=str)],
            "reviewed_records_sha256": digest_object(records), "inputs": inputs,
            "runtime": {"python": sys.executable, "torch": torch.__version__,
                        "numpy": np.__version__, "device": str(device),
                        "cuda": torch.version.cuda, "threads": torch.get_num_threads()},
            "preprocess": PREPROCESS, "geometry_weight": 0.,
            "real_curve_loss_implemented": False, "optimizer": "AdamW, weight_decay=0.01",
            "matching": "maximum cardinality, then IoU; strict IoU>threshold",
            "checkpoint_selection": "predeclared last optimizer step; no tuning"}


def bind_or_verify(run_dir, payload):
    path = run_dir / "run_binding.json"
    if path.exists():
        existing = read_json(path)
        if existing.get("payload") != payload or existing.get("payload_sha256") != digest_object(payload):
            raise RuntimeError("Run inputs/configuration changed. Use an explicit new --run-id; do not overwrite")
    else:
        if any(run_dir.iterdir()):
            raise RuntimeError("Unbound run directory is not empty; refusing to bind over unknown output")
        atomic_json(path, {"created_utc": utc_now(), "payload_sha256": digest_object(payload), "payload": payload})
    return sha256(path)


def new_model(arm, protocol, device):
    if sha256(arm["checkpoint"]) != SOURCE_SHA[arm["name"]]:
        raise RuntimeError("Source checkpoint changed")
    model = GeometryDetector(Path(protocol["source_assets"]), pretrained=True)
    source = torch.load(arm["checkpoint"], map_location="cpu", weights_only=False)
    if "model" not in source:
        raise RuntimeError("Pinned checkpoint lacks model state")
    model.load_state_dict(source["model"], strict=True)
    model.encoder.requires_grad_(False).eval()
    return model.to(device)


def checkpoint_value(model, optimizer, arm, training, binding_sha, step, history, device):
    return {"schema_version": 1, "formal_training": True, "arm": arm["name"],
            "source_sha256": arm["sha256"], "binding_sha256": binding_sha,
            "training": training, "device": str(device), "completed_optimizer_steps": step,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state(),
            "model_state_sha256": model_state_hash(model), "history": history,
            "created_utc": utc_now(), "scheduler": None, "amp_scaler": None,
            "sampling": "stateless SeedSequence(seed, one-based optimizer step,9173); no worker RNG"}


def validate_resume(saved, arm, training, binding_sha, train_records, device):
    required = {"model", "optimizer", "rng", "history", "model_state_sha256", "sampling"}
    if not required.issubset(saved) or not {"python", "numpy", "torch", "cuda"}.issubset(saved.get("rng", {})):
        raise RuntimeError("Incomplete resume checkpoint")
    if (saved.get("schema_version") != 1 or saved.get("formal_training") is not True
            or saved.get("arm") != arm["name"] or saved.get("source_sha256") != arm["sha256"]
            or saved.get("binding_sha256") != binding_sha or saved.get("training") != training
            or saved.get("device") != str(device)):
        raise RuntimeError("Checkpoint provenance/configuration mismatch")
    step = saved.get("completed_optimizer_steps")
    if type(step) is not int or not 1 <= step <= training["steps"]:
        raise RuntimeError("Invalid optimizer progress")
    if len(saved["history"]) != step:
        raise RuntimeError("Missing optimizer-step history")
    for index, row in enumerate(saved["history"], 1):
        expected = batch_records(train_records, training["seed"], index, training["effective_batch"])
        if row.get("step") != index or row.get("sample_ids") != [r["id"] for r in expected]:
            raise RuntimeError("Resume sequence is missing, duplicated, or uses a different sample order")
        if not math.isfinite(row["loss"]):
            raise RuntimeError("Nonfinite checkpoint history")
    if not isinstance(saved["optimizer"], dict) or not {"state", "param_groups"}.issubset(saved["optimizer"]):
        raise RuntimeError("Incomplete optimizer state")
    return step


def verify_checkpoint_index(directory):
    index_path = directory / "resume.json"
    files = sorted(p.name for p in directory.glob("step_*.pt"))
    if not index_path.exists():
        if files or (directory / "final.pt").exists():
            raise RuntimeError("Checkpoint files exist without an integrity index")
        return {"checkpoints": []}
    index = read_json(index_path)
    if files != sorted(e["file"] for e in index["checkpoints"]):
        raise RuntimeError("Checkpoint file set changed or interrupted before index commit")
    last = 0
    for entry in index["checkpoints"]:
        name = entry["file"]
        if not re.fullmatch(r"step_[0-9]{6}\.pt", name) or entry["step"] <= last:
            raise RuntimeError("Invalid checkpoint index order/path")
        last = entry["step"]
        if sha256(directory / name) != entry["sha256"]:
            raise RuntimeError("Checkpoint integrity mismatch")
    if "final" in index and sha256(directory / "final.pt") != index["final"]["sha256"]:
        raise RuntimeError("Final checkpoint integrity mismatch")
    return index


def save_checkpoint_once(directory, saved, index):
    name = f"step_{saved['completed_optimizer_steps']:06d}.pt"
    target = directory / name
    if target.exists():
        raise FileExistsError("Immutable step checkpoint already exists")
    atomic_checkpoint(target, saved)
    index["checkpoints"].append({"file": name, "step": saved["completed_optimizer_steps"], "sha256": sha256(target)})
    atomic_json(directory / "resume.json", index)


def train_arm(arm, protocol, dataset, binding_sha, run_dir, device):
    training = protocol["training"]
    directory = run_dir / "checkpoints" / arm["name"]
    directory.mkdir(parents=True, exist_ok=True)
    index = verify_checkpoint_index(directory)
    seed_all(training["seed"])
    model = new_model(arm, protocol, device)
    frozen_hash = model_state_hash(model.encoder)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=training["learning_rate"], weight_decay=.01)
    seed_all(training["seed"])
    start, history = 0, []
    if index["checkpoints"]:
        saved = torch.load(directory / index["checkpoints"][-1]["file"], map_location="cpu", weights_only=False)
        start = validate_resume(saved, arm, training, binding_sha, dataset["train"], device)
        model.load_state_dict(saved["model"], strict=True)
        if model_state_hash(model) != saved["model_state_sha256"]:
            raise RuntimeError("Restored model state differs")
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])
        history = saved["history"]
        del saved
    # Validate every reviewed training box before beginning either source arm.
    for step in range(start + 1, training["steps"] + 1):
        records = batch_records(dataset["train"], training["seed"], step, training["effective_batch"])
        metrics = update_once(model, optimizer, make_batch(records), training["microbatch"], device)
        history.append({"step": step, "sample_ids": [r["id"] for r in records], **metrics})
        if step % training["checkpoint_every"] == 0 or step == training["steps"]:
            if model_state_hash(model.encoder) != frozen_hash:
                raise RuntimeError("Frozen DINO state changed")
            saved = checkpoint_value(model, optimizer, arm, training, binding_sha, step, history, device)
            save_checkpoint_once(directory, saved, index)
            print(json.dumps({"arm": arm["name"], "optimizer_step": step, "loss": metrics["loss"]}), flush=True)
    final_path = directory / "final.pt"
    if final_path.exists():
        if "final" not in index:
            raise RuntimeError("Final exists without integrity record")
    else:
        saved = checkpoint_value(model, optimizer, arm, training, binding_sha, training["steps"], history, device)
        atomic_checkpoint(final_path, saved)
        index["final"] = {"sha256": sha256(final_path), "step": training["steps"]}
        atomic_json(directory / "resume.json", index)
    # Reload the final independently, including strict architecture validation.
    final = torch.load(final_path, map_location="cpu", weights_only=False)
    validate_resume(final, arm, training, binding_sha, dataset["train"], device)
    if final["completed_optimizer_steps"] != training["steps"]:
        raise RuntimeError("Final checkpoint is not the predeclared last optimizer step")
    model.load_state_dict(final["model"], strict=True)
    if model_state_hash(model) != final["model_state_sha256"]:
        raise RuntimeError("Final strict reload failed")
    del model, optimizer, final
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"arm": arm["name"], "path": str(final_path), "sha256": sha256(final_path),
            "source_sha256": arm["sha256"], "completed_optimizer_steps": training["steps"]}


def lock_finals(run_dir, finals, protocol, binding_sha):
    payload = {"binding_sha256": binding_sha, "finals": finals, "inference": protocol["inference"],
               "preprocess": PREPROCESS, "selection": "fixed final optimizer step for both arms"}
    target = run_dir / "final_lock.json"
    if target.exists():
        if read_json(target).get("payload") != payload:
            raise RuntimeError("Final lock cannot be changed")
    else:
        atomic_json(target, {"locked_utc": utc_now(), "payload": payload})
    verify_final_lock(run_dir, binding_sha)
    return sha256(target)


def verify_final_lock(run_dir, binding_sha):
    lock = read_json(run_dir / "final_lock.json")["payload"]
    if lock["binding_sha256"] != binding_sha or {r["arm"] for r in lock["finals"]} != set(SOURCE_SHA):
        raise RuntimeError("Both final source arms must be locked before held-out inference")
    for row in lock["finals"]:
        if row["source_sha256"] != SOURCE_SHA[row["arm"]] or sha256(row["path"]) != row["sha256"]:
            raise RuntimeError("Locked final checkpoint changed")
    return lock


def evaluate_arm(arm, protocol, dataset, run_dir, binding_sha, device, split):
    lock = verify_final_lock(run_dir, binding_sha)
    final = next(row for row in lock["finals"] if row["arm"] == arm["name"])
    target = run_dir / "evaluation" / split / arm["name"]
    target.mkdir(parents=True, exist_ok=True)
    completed = target / "complete.json"
    if completed.exists():
        receipt = read_json(completed)
        if receipt["final_lock_sha256"] != sha256(run_dir / "final_lock.json"):
            raise RuntimeError("Evaluation lock signature changed")
        for row in receipt["files"]:
            if sha256(row["path"]) != row["sha256"]:
                raise RuntimeError("Existing evaluation changed")
        return read_json(target / "summary.json")
    model = new_model(arm, protocol, device)
    saved = torch.load(final["path"], map_location="cpu", weights_only=False)
    validate_resume(saved, arm, protocol["training"], binding_sha, dataset["train"], device)
    if saved["completed_optimizer_steps"] != protocol["training"]["steps"]:
        raise RuntimeError("Held-out evaluation requires the predeclared final optimizer step")
    model.load_state_dict(saved["model"], strict=True)
    if model_state_hash(model) != saved["model_state_sha256"]:
        raise RuntimeError("Evaluation model signature mismatch")
    del saved
    model.eval()
    records = []
    files = []
    for row in dataset[split]:
        # No labels enter the forward pass, candidate selection, threshold or NMS.
        with torch.no_grad():
            output = model(record_image(row).unsqueeze(0).to(device))
        infer = protocol["inference"]
        predicted224 = decode_detections(output, score_threshold=infer["score_threshold"],
                                         nms_iou=infer["nms_iou"], topk=10)[0]
        candidate224 = decode_detections(output, score_threshold=0., nms_iou=1., topk=10)[0]
        predicted = original_predictions(predicted224, row["width"], row["height"])
        candidates = original_predictions(candidate224, row["width"], row["height"])
        match = match_one_to_one(predicted, row["boxes"], infer["iou_threshold"])
        logits = output["center_logits"][0, 0].detach().float().cpu().numpy()
        probability = output["center_logits"][0, 0].sigmoid().detach().float().cpu().numpy()
        # Hash-derived filenames avoid path traversal through annotation IDs.
        key = hashlib.sha256(row["id"].encode()).hexdigest()[:20]
        heatmap_path = target / (key + ".center.npz")
        temp = heatmap_path.with_name(heatmap_path.name + ".tmp-" + str(os.getpid()))
        with temp.open("wb") as stream:
            np.savez_compressed(stream, center_logits=logits, center_probability=probability,
                                original_width=row["width"], original_height=row["height"],
                                input_size=224, output_stride=4)
        os.replace(temp, heatmap_path)
        gt_scores = gt_region_scores(probability, row["boxes"], row["width"], row["height"])
        all_iou = iou_matrix([[p[k] for k in ("x1", "y1", "x2", "y2")] for p in candidates], row["boxes"])
        for i, score in enumerate(gt_scores):
            score["candidate_max_iou"] = float(all_iou[:, i].max()) if len(candidates) else 0.
        record = {"id": row["id"], "image_path": row["path"], "image_sha256": row["sha256"],
                  "width": row["width"], "height": row["height"], "group_id": row["group_id"],
                  "split": split, "arm": arm["name"], "source_sha256": arm["sha256"],
                  "final_sha256": final["sha256"], "binding_sha256": binding_sha,
                  "ground_truth_boxes_native": row["boxes"], "predictions_native": predicted,
                  "top10_candidates_before_threshold_and_nms_native": candidates,
                  "top10_candidates_input224": candidate224, "predictions_input224": predicted224,
                  "gt_region_scores": gt_scores, "center_heatmap": str(heatmap_path),
                  "candidate_iou_matrix": all_iou.tolist(), "preprocess": PREPROCESS, **match}
        record_path = target / (key + ".json")
        atomic_json(record_path, record)
        files += [bound_file(heatmap_path), bound_file(record_path)]
        records.append(record)
    summary = {"split": split, "arm": arm["name"], "image_count": len(records),
               "source_sha256": arm["sha256"], "final_sha256": final["sha256"],
               "binding_sha256": binding_sha, "thresholds": protocol["inference"],
               "metrics": pooled_metrics(records),
               "negative_images": pooled_metrics([r for r in records if r["gt_count"] == 0]),
               "scope": "internal date-group holdout; not external expert-confirmed new events",
               "real_curve_loss_implemented": False, "no_threshold_or_checkpoint_selection": True}
    atomic_json(target / "summary.json", summary)
    files.append(bound_file(target / "summary.json"))
    atomic_json(completed, {"completed_utc": utc_now(), "final_lock_sha256": sha256(run_dir / "final_lock.json"),
                           "files": files})
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def formal_run(protocol, device, run_id=None):
    from continue_project import acceptance
    review = acceptance()
    if not review.get("passed"):
        raise RuntimeError("Independent engine acceptance required: " + review.get("reason", "not PASS"))
    sources = common.verify_sources()
    validate_protocol(protocol)
    dataset = common.load_reviewed_dataset()  # Never falls back to historical diagnostic images.
    for row in dataset["train"]:
        detection_targets([scale_boxes(row["boxes"], row["width"], row["height"])])
    if run_id:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
            raise ValueError("run-id must be a short path-free alphanumeric name")
        run_dir = ROOT / "results" / "runs" / run_id
    else:
        run_dir = ROOT / "results" / "formal"
    run_dir.mkdir(parents=True, exist_ok=True)
    binding_sha = bind_or_verify(run_dir, binding_payload(protocol, sources, dataset, device))
    finals = [train_arm(arm, protocol, dataset, binding_sha, run_dir, device) for arm in protocol["arms"]]
    lock_finals(run_dir, finals, protocol, binding_sha)
    # Convenience pointer for the project status wrapper, never the authority.
    atomic_json(ROOT / "results/final_lock.json", {"run_dir": str(run_dir),
                "path": str(run_dir / "final_lock.json"), "sha256": sha256(run_dir / "final_lock.json")})
    summaries = [evaluate_arm(arm, protocol, dataset, run_dir, binding_sha, device, split)
                 for split in ("dev", "test") for arm in protocol["arms"]]
    result = {"status": "complete", "formal_training": True, "run_dir": str(run_dir),
              "completed_optimizer_steps_per_arm": protocol["training"]["steps"],
              "run_binding_sha256": binding_sha, "summaries": summaries,
              "scope": "internal date-group holdout; effectiveness must be assessed from measured results"}
    atomic_json(run_dir / "run_status.json", result)
    return result


def smoke(protocol, device):
    """One synthetic CPU update, strict checkpoint reload and frozen-DINO check."""
    from snapshots.synthetic import generate_sample
    common.verify_sources()
    validate_protocol(protocol)
    seed_all(protocol["training"]["seed"])
    directory = ROOT / "results" / "smoke" / (str(os.getpid()) + "_" + utc_now().replace(":", "-").replace("+", "_"))
    directory.mkdir(parents=True, exist_ok=False)
    arm = next(a for a in protocol["arms"] if a["name"] == "geometry_pretrained")
    model = new_model(arm, protocol, device)
    encoder_before = model_state_hash(model.encoder)
    before = model_state_hash(model, trainable_only=True)
    # Fixed positive synthetic fixture exercises wh/offset as well as heatmaps.
    sample = generate_sample(1, split="bridge_smoke_only", base_seed=protocol["training"]["seed"])
    batch = {"image": torch.from_numpy(sample["image"]).unsqueeze(0), "boxes": [sample["boxes"]],
             "curve": torch.zeros(1, 1, 56, 56), "tangent": torch.zeros(1, 2, 56, 56),
             "tangent_valid": torch.zeros(1, 1, 56, 56)}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    metrics = update_once(model, optimizer, batch, 1, device)
    saved = {"formal_training": False, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "rng": rng_state(), "completed_optimizer_steps": 1}
    checkpoint = directory / "smoke.pt"
    atomic_checkpoint(checkpoint, saved)
    reloaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    expected = model_state_hash(model)
    model.load_state_dict(reloaded["model"], strict=True)
    optimizer.load_state_dict(reloaded["optimizer"])
    restore_rng(reloaded["rng"])
    result = {"status": "PASS", "formal_training": False, "real_images_used": 0,
              "completed_optimizer_steps": 1, "device": str(device), "metrics": metrics,
              "source_sha256": arm["sha256"], "encoder_unchanged": encoder_before == model_state_hash(model.encoder),
              "trainable_state_changed": before != model_state_hash(model, True),
              "strict_reload": expected == model_state_hash(model), "output_dir": str(directory),
              "real_curve_loss_implemented": False, "transfer_effectiveness_claim": None}
    if not all(result[k] for k in ("encoder_unchanged", "trainable_state_changed", "strict_reload")):
        raise RuntimeError("Smoke state validation failed")
    atomic_json(directory / "smoke_result.json", result)
    atomic_json(ROOT / "results/smoke_latest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--run-id", help="Explicit fresh run namespace when reviewed inputs change")
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cpu" if args.smoke and args.device == "auto" else
                          "cuda" if args.device == "cuda" or args.device == "auto" and torch.cuda.is_available() else "cpu")
    try:
        with ProcessLock(ROOT):
            protocol = common.load_protocol()
            result = smoke(protocol, device) if args.smoke else formal_run(protocol, device, args.run_id)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException as exc:
        record = {"utc": utc_now(), "formal_training_requested": args.run, "error_type": type(exc).__name__,
                  "message": str(exc), "traceback": traceback.format_exc()}
        error_path = ROOT / "results/errors" / (uuid.uuid4().hex + ".json")
        atomic_json(error_path, record)
        atomic_json(ROOT / "results" / ("smoke_error.json" if args.smoke else "run_error.json"),
                    {"path": str(error_path), "sha256": sha256(error_path), **record})
        raise


if __name__ == "__main__":
    main()
