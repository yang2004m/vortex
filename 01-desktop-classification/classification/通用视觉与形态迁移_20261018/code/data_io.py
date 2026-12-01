"""Stateless paired sampling, signed image reads, and input-first masking."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from losses import detection_targets
from runtime import read_json, local_path
from synthetic import generate_sample, sample_seed


def records_from_manifest(root, filename):
    value = read_json(local_path(root, filename))
    records = value if isinstance(value, list) else value.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"Nonempty records list required: {filename}")
    result = []
    for item in records:
        row = dict(item)
        path = Path(row["path"])
        row["path"] = str(path if path.is_absolute() else Path(root) / path)
        if not row.get("sha256") or not isinstance(row.get("bytes"), int):
            raise ValueError("Every sampled real input requires SHA256 and bytes")
        result.append(row)
    return result


def read_rgb(record, size=224):
    raw = Path(record["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"] or len(raw) != record["bytes"]:
        raise RuntimeError(f"Signed real input changed: {record['path']}")
    with Image.open(io.BytesIO(raw)) as image:
        for key, actual in zip(("width", "height"), image.size):
            if record.get(key) is not None and int(record[key]) != actual:
                raise RuntimeError(f"Image size changed: {record['path']}")
        array = np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), np.float32).copy() / 255.
    return torch.from_numpy(array).permute(2, 0, 1)


def family_sample(logical_index, split, seed, target_family):
    for attempt in range(1024):
        raw_index = logical_index * 1024 + attempt
        sample = generate_sample(raw_index, split=split, base_seed=seed)
        families = {item["family"] for item in sample["meta"]["instances"] if item["is_target"]}
        if families.issubset({target_family}):
            sample["meta"].update(logical_index=logical_index, raw_index=raw_index, family_filter_attempt=attempt,
                                  allowed_target_family=target_family)
            return sample
    raise RuntimeError(f"Family holdout filtering exhausted for {split}/{logical_index}")


def synthetic_batch(step, batch_size, seed, split="train", target_family="log_spiral"):
    samples = [family_sample((step - 1) * batch_size + i, split, seed, target_family) for i in range(batch_size)]
    batch = {name: torch.from_numpy(np.stack([sample[name] for sample in samples])) for name in ("image", "curve", "tangent", "tangent_valid")}
    batch["boxes"] = [sample["boxes"] for sample in samples]
    batch["meta"] = [sample["meta"] for sample in samples]
    # Generation already rejects this; the target encoder is the final hard gate.
    targets = detection_targets(batch["boxes"])
    if targets["collision_count"]:
        raise RuntimeError("Synthetic target collision")
    return batch


def batch_digest(batch):
    digest = hashlib.sha256()
    for key in ("image", "curve", "tangent", "tangent_valid"):
        digest.update(batch[key].numpy().tobytes())
    for box in batch["boxes"]:
        digest.update(np.asarray(box, dtype=np.float32).tobytes())
    return digest.hexdigest()


def microbatches(batch, size, device):
    for start in range(0, len(batch["image"]), size):
        stop = start + size
        value = {key: tensor[start:stop].to(device) for key, tensor in batch.items() if isinstance(tensor, torch.Tensor)}
        value["boxes"] = batch["boxes"][start:stop]
        if "loss_normalizers" in batch:
            value["loss_normalizers"] = batch["loss_normalizers"]
        yield value


def mask_images(clean, auxiliary_index, seed, mask_ratio=.5, mask_namespace="auxiliary_mask"):
    if not 0 < mask_ratio < 1:
        raise ValueError("Mask ratio must be inside (0,1)")
    masks = []
    for image_index in range(len(clean)):
        mask_rng = np.random.default_rng(sample_seed(auxiliary_index * len(clean) + image_index, mask_namespace, seed))
        coarse = np.zeros(14 * 14, dtype=np.float32)
        coarse[mask_rng.permutation(len(coarse))[:int(round(len(coarse) * mask_ratio))]] = 1.
        masks.append(torch.from_numpy(coarse.reshape(1, 14, 14)))
    mask56 = F.interpolate(torch.stack(masks), size=(56, 56), mode="nearest")
    mask224 = F.interpolate(mask56, size=(224, 224), mode="nearest")
    # Crucially mask before GeometryDetector, so both DINO and detail see it.
    masked = clean * (1. - mask224) + .5 * mask224
    metadata = {"auxiliary_index": auxiliary_index, "mask_namespace": mask_namespace,
                "mask_sha256": hashlib.sha256(mask56.numpy().tobytes()).hexdigest(),
                "masked_cells": int(mask56.sum()), "input_masked_before_all_branches": True}
    return clean, masked, mask56, metadata


def auxiliary_batch(records, auxiliary_index, batch_size, seed, mask_ratio=.5,
                    sampling_namespace="auxiliary_sampling", mask_namespace="auxiliary_mask"):
    rng = np.random.default_rng(sample_seed(auxiliary_index, sampling_namespace, seed))
    fractions = rng.random(batch_size)
    indices = np.floor(fractions * len(records)).astype(int)
    selected = [records[int(index)] for index in indices]
    clean = torch.stack([read_rgb(row) for row in selected])
    clean, masked, mask56, metadata = mask_images(clean, auxiliary_index, seed, mask_ratio, mask_namespace)
    metadata.update(indices=indices.tolist(), sampling_fractions=fractions.tolist(),
                    input_sha256=[row["sha256"] for row in selected])
    return clean, masked, mask56, metadata


def synthetic_auxiliary(auxiliary_index, batch_size, seed, mask_ratio=.5):
    samples = [family_sample((auxiliary_index - 1) * batch_size + i, "auxiliary_synthetic", seed, "log_spiral") for i in range(batch_size)]
    clean = torch.from_numpy(np.stack([sample["image"] for sample in samples]))
    clean, masked, mask56, metadata = mask_images(clean, auxiliary_index, seed, mask_ratio, "domain_mask")
    metadata.update(raw_indices=[sample["meta"]["raw_index"] for sample in samples],
                    input_sha256=[hashlib.sha256(sample["image"].tobytes()).hexdigest() for sample in samples])
    return clean, masked, mask56, metadata


def diagnostic_groups(root, filename):
    value = read_json(local_path(root, filename))
    groups = value.get("groups") if isinstance(value, dict) else None
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Diagnostic manifest requires named groups")
    result = {}
    for name, group in groups.items():
        records = group if isinstance(group, list) else group.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError(f"Diagnostic group {name} has no records")
        result[name] = []
        for item in records:
            row = dict(item)
            path = Path(row["path"])
            row["path"] = str(path if path.is_absolute() else Path(root) / path)
            result[name].append(row)
    return result
