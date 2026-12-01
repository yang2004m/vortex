"""Frozen dataset manifest, deterministic schedule, and dataset wrappers."""

from __future__ import print_function

import contextlib
import csv
import gzip
import hashlib
import json
import os
import random
import re
from pathlib import Path

from runtime_bootstrap import bootstrap_windows_conda_dlls

DLL_BOOTSTRAP = bootstrap_windows_conda_dlls()

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode


EXPECTED_DATA_ROOT = Path(
    r"D:\Study\classification\data\Aurora-tscam调整后"
).resolve()
EXPECTED_COUNTS = {
    "train": {"0": 1922, "1": 2458},
    "val": {"0": 460, "1": 635},
}
CLASS_TO_IDX = {"0": 0, "1": 1}
SEMANTIC_ALIASES = {"0": "non_vortex", "1": "vortex"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
FRAME_PATTERN = re.compile(r"(N\d{8}G\d{6})", re.IGNORECASE)


def ensure_within(path, root):
    resolved = Path(path).resolve()
    resolved_root = Path(root).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError:
        raise RuntimeError("Path escapes allowed root: {}".format(resolved))
    return resolved


def file_sha256(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def canonical_frame_id(filename):
    match = FRAME_PATTERN.search(Path(filename).stem)
    return match.group(1).upper() if match else None


def _iter_class_files(class_dir):
    files = []
    for path in class_dir.rglob("*"):
        if path.is_file():
            files.append(path)
    return sorted(files, key=lambda value: str(value.relative_to(class_dir)).lower())


def build_dataset_manifest(data_root):
    data_root = Path(data_root).resolve()
    if data_root != EXPECTED_DATA_ROOT:
        raise RuntimeError(
            "Data root is not the frozen root: {} != {}".format(
                data_root, EXPECTED_DATA_ROOT
            )
        )
    rows = []
    counts = {}
    for split in ("train", "val"):
        split_dir = ensure_within(data_root / split, data_root)
        if not split_dir.is_dir():
            raise RuntimeError("Missing split directory: {}".format(split_dir))
        class_dirs = sorted(
            [path for path in split_dir.iterdir() if path.is_dir()],
            key=lambda value: value.name,
        )
        names = [path.name for path in class_dirs]
        if names != ["0", "1"]:
            raise RuntimeError("Unexpected classes in {}: {}".format(split, names))
        counts[split] = {}
        for class_dir in class_dirs:
            class_name = class_dir.name
            files = _iter_class_files(class_dir)
            counts[split][class_name] = len(files)
            for path in files:
                resolved = ensure_within(path, data_root)
                suffix = resolved.suffix.lower()
                if suffix != ".jpg":
                    raise RuntimeError(
                        "Frozen dataset must contain only JPG files: {}".format(resolved)
                    )
                relative = resolved.relative_to(data_root).as_posix()
                rows.append(
                    {
                        "split": split,
                        "class_name": class_name,
                        "class_id": CLASS_TO_IDX[class_name],
                        "semantic_alias": SEMANTIC_ALIASES[class_name],
                        "relative_path": relative,
                        "absolute_path": str(resolved),
                        "filename": resolved.name,
                        "canonical_frame_id": canonical_frame_id(resolved.name) or "",
                        "size_bytes": int(resolved.stat().st_size),
                        "sha256": file_sha256(resolved),
                    }
                )
    if counts != EXPECTED_COUNTS:
        raise RuntimeError(
            "Dataset count mismatch: {} != {}".format(counts, EXPECTED_COUNTS)
        )
    if len(rows) != 5475:
        raise RuntimeError("Expected 5475 files, found {}".format(len(rows)))
    relative_paths = [row["relative_path"].lower() for row in rows]
    if len(relative_paths) != len(set(relative_paths)):
        raise RuntimeError("Dataset manifest contains duplicate relative paths")
    return rows, counts


def manifest_sha256(rows):
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item["relative_path"]):
        digest.update(row["relative_path"].encode("utf-8"))
        digest.update(str(row["class_id"]).encode("ascii"))
        digest.update(str(row["size_bytes"]).encode("ascii"))
        digest.update(row["sha256"].encode("ascii"))
    return digest.hexdigest().upper()


def _hash_groups(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["sha256"], []).append(row)
    return groups


def _frame_groups(rows):
    groups = {}
    for row in rows:
        frame_id = row["canonical_frame_id"]
        if frame_id:
            groups.setdefault(frame_id, []).append(row)
    return groups


def audit_manifest(rows, loc_test_dir=None):
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    train_hashes = _hash_groups(train_rows)
    val_hashes = _hash_groups(val_rows)
    shared_hashes = sorted(set(train_hashes).intersection(val_hashes))
    train_internal = sorted(
        key for key, values in train_hashes.items() if len(values) > 1
    )
    val_internal = sorted(
        key for key, values in val_hashes.items() if len(values) > 1
    )

    train_names = {row["filename"].lower() for row in train_rows}
    val_names = {row["filename"].lower() for row in val_rows}
    train_frames = _frame_groups(train_rows)
    val_frames = _frame_groups(val_rows)
    shared_frames = sorted(set(train_frames).intersection(val_frames))
    affected_train = sum(len(train_frames[key]) for key in shared_frames)
    affected_val = sum(len(val_frames[key]) for key in shared_frames)
    cross_pairs = sum(
        len(train_frames[key]) * len(val_frames[key]) for key in shared_frames
    )
    conflicting_shared_frames = []
    conflicting_cross_pairs = 0
    for key in shared_frames:
        train_labels = {row["class_id"] for row in train_frames[key]}
        val_labels = {row["class_id"] for row in val_frames[key]}
        if train_labels != val_labels:
            conflicting_shared_frames.append(key)
        for left in train_frames[key]:
            for right in val_frames[key]:
                if left["class_id"] != right["class_id"]:
                    conflicting_cross_pairs += 1

    internal_train_conflicts = sum(
        1
        for values in train_frames.values()
        if len({row["class_id"] for row in values}) > 1
    )
    internal_val_conflicts = sum(
        1
        for values in val_frames.values()
        if len({row["class_id"] for row in values}) > 1
    )

    loc_summary = {
        "image_count": 0,
        "filename_intersection": 0,
        "sha256_intersection": 0,
        "canonical_frame_intersection": 0,
    }
    if loc_test_dir is not None:
        loc_dir = Path(loc_test_dir).resolve()
        loc_files = sorted(
            [
                path
                for path in loc_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ],
            key=lambda value: value.name.lower(),
        )
        loc_summary["image_count"] = len(loc_files)
        loc_names = {path.name.lower() for path in loc_files}
        loc_hashes = {file_sha256(path) for path in loc_files}
        loc_frames = {
            canonical_frame_id(path.name)
            for path in loc_files
            if canonical_frame_id(path.name)
        }
        pool_names = train_names.union(val_names)
        pool_hashes = set(train_hashes).union(val_hashes)
        pool_frames = set(train_frames).union(val_frames)
        loc_summary.update(
            {
                "filename_intersection": len(loc_names.intersection(pool_names)),
                "sha256_intersection": len(loc_hashes.intersection(pool_hashes)),
                "canonical_frame_intersection": len(loc_frames.intersection(pool_frames)),
            }
        )

    return {
        "manifest_sha256": manifest_sha256(rows),
        "total_images": len(rows),
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "class_to_idx": dict(CLASS_TO_IDX),
        "semantic_aliases": dict(SEMANTIC_ALIASES),
        "train_val_shared_sha256_count": len(shared_hashes),
        "train_internal_duplicate_sha256_groups": len(train_internal),
        "val_internal_duplicate_sha256_groups": len(val_internal),
        "train_val_shared_filename_count": len(train_names.intersection(val_names)),
        "train_canonical_frame_count": len(train_frames),
        "val_canonical_frame_count": len(val_frames),
        "shared_canonical_frame_count": len(shared_frames),
        "affected_train_images_by_shared_frame": affected_train,
        "affected_val_images_by_shared_frame": affected_val,
        "cross_split_same_frame_file_pairs": cross_pairs,
        "shared_frame_label_conflict_count": len(conflicting_shared_frames),
        "cross_split_different_label_pairs": conflicting_cross_pairs,
        "train_internal_frame_label_conflicts": internal_train_conflicts,
        "val_internal_frame_label_conflicts": internal_val_conflicts,
        "accepted_legacy_split_leakage": True,
        "loc_test_isolation": loc_summary,
    }


def write_manifest_csv(path, rows):
    fieldnames = [
        "split",
        "class_name",
        "class_id",
        "semantic_alias",
        "relative_path",
        "filename",
        "canonical_frame_id",
        "size_bytes",
        "sha256",
    ]
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _derived_seed(seed, epoch, relative_path):
    payload = "{}|{}|{}".format(int(seed), int(epoch), relative_path).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2 ** 63)


def _order_seed(seed, epoch):
    payload = "order|{}|{}".format(int(seed), int(epoch)).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def build_training_schedule(train_rows, seed, epochs):
    ordered_rows = sorted(train_rows, key=lambda row: row["relative_path"])
    schedule_epochs = []
    for epoch in range(1, int(epochs) + 1):
        order = list(range(len(ordered_rows)))
        random.Random(_order_seed(seed, epoch)).shuffle(order)
        if len(order) != len(set(order)) or len(order) != len(ordered_rows):
            raise RuntimeError("Invalid permutation for epoch {}".format(epoch))
        augmentation_seeds = [
            _derived_seed(seed, epoch, row["relative_path"])
            for row in ordered_rows
        ]
        if len(augmentation_seeds) != len(set(augmentation_seeds)):
            raise RuntimeError("Augmentation seed collision at epoch {}".format(epoch))
        order_digest = hashlib.sha256(
            ",".join(str(value) for value in order).encode("ascii")
        ).hexdigest().upper()
        augmentation_digest = hashlib.sha256(
            ",".join(str(value) for value in augmentation_seeds).encode("ascii")
        ).hexdigest().upper()
        schedule_epochs.append(
            {
                "epoch": epoch,
                "order": order,
                "augmentation_seeds": augmentation_seeds,
                "order_sha256": order_digest,
                "augmentation_sha256": augmentation_digest,
            }
        )
    return {
        "version": 1,
        "seed": int(seed),
        "epochs": int(epochs),
        "sample_count": len(ordered_rows),
        "relative_paths_sha256": hashlib.sha256(
            "\n".join(row["relative_path"] for row in ordered_rows).encode("utf-8")
        ).hexdigest().upper(),
        "schedule": schedule_epochs,
    }


def save_schedule_gzip(path, schedule):
    with gzip.open(str(path), "wt", encoding="utf-8", newline="") as handle:
        json.dump(schedule, handle, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_schedule_gzip(path):
    with gzip.open(str(path), "rt", encoding="utf-8") as handle:
        return json.load(handle)


def schedule_summary(schedule):
    return {
        "version": schedule["version"],
        "seed": schedule["seed"],
        "epochs": schedule["epochs"],
        "sample_count": schedule["sample_count"],
        "relative_paths_sha256": schedule["relative_paths_sha256"],
        "epoch_order_sha256": [
            row["order_sha256"] for row in schedule["schedule"]
        ],
        "epoch_augmentation_sha256": [
            row["augmentation_sha256"] for row in schedule["schedule"]
        ],
    }


def build_transforms(image_size=440, color_jitter=0.2):
    train_transform = transforms.Compose(
        [
            transforms.Resize(
                (int(image_size), int(image_size)),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.Grayscale(num_output_channels=1),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                color_jitter, color_jitter, color_jitter, 0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize(
                (int(image_size), int(image_size)),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    return train_transform, val_transform


@contextlib.contextmanager
def isolated_rng(seed):
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    try:
        random.seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32))
        torch.manual_seed(int(seed))
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)


class ManifestDataset(Dataset):
    def __init__(self, rows, transform, schedule=None):
        self.rows = sorted(rows, key=lambda row: row["relative_path"])
        self.transform = transform
        self.schedule = schedule
        self.epoch = 1
        if schedule is not None and schedule["sample_count"] != len(self.rows):
            raise RuntimeError("Schedule sample count does not match dataset")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[int(index)]
        with Image.open(row["absolute_path"]) as source:
            image = source.convert("RGB")
            if self.schedule is None:
                tensor = self.transform(image)
            else:
                epoch_row = self.schedule["schedule"][self.epoch - 1]
                seed = epoch_row["augmentation_seeds"][int(index)]
                with isolated_rng(seed):
                    tensor = self.transform(image)
        return tensor, int(row["class_id"]), row["relative_path"], row["sha256"]


class FrozenEpochSampler(Sampler):
    def __init__(self, schedule):
        self.schedule = schedule
        self.epoch = 1

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        return iter(self.schedule["schedule"][self.epoch - 1]["order"])

    def __len__(self):
        return int(self.schedule["sample_count"])
