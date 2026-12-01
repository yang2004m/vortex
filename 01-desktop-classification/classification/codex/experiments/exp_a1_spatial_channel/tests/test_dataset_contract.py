from __future__ import print_function

import shutil
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from dataset_contract import (
    CLASS_TO_IDX,
    EXPECTED_COUNTS,
    EXPECTED_DATA_ROOT,
    ManifestDataset,
    build_training_schedule,
    build_transforms,
)
from integrity import TEMPORARY_ROOT


class DatasetContractTests(unittest.TestCase):
    def test_frozen_directory_counts_without_loading_images(self):
        self.assertTrue(EXPECTED_DATA_ROOT.is_dir())
        actual = {}
        for split in ("train", "val"):
            actual[split] = {}
            for class_name in ("0", "1"):
                actual[split][class_name] = len(
                    list((EXPECTED_DATA_ROOT / split / class_name).glob("*.jpg"))
                )
        self.assertEqual(actual, EXPECTED_COUNTS)
        self.assertEqual(CLASS_TO_IDX, {"0": 0, "1": 1})

    def test_schedule_is_complete_unique_and_reproducible(self):
        rows = [
            {"relative_path": "train/0/example_{:02d}.jpg".format(index)}
            for index in range(20)
        ]
        left = build_training_schedule(rows, seed=26, epochs=4)
        right = build_training_schedule(rows, seed=26, epochs=4)
        self.assertEqual(left, right)
        for epoch in left["schedule"]:
            self.assertEqual(sorted(epoch["order"]), list(range(20)))
            self.assertEqual(len(set(epoch["augmentation_seeds"])), 20)

    def test_same_schedule_produces_bitwise_same_augmentation(self):
        TEMPORARY_ROOT.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="dataset_test_", dir=str(TEMPORARY_ROOT)))
        try:
            image_path = directory / "sample.jpg"
            pixels = Image.new("RGB", (32, 32), color=(40, 120, 220))
            pixels.save(str(image_path), format="JPEG")
            rows = [
                {
                    "absolute_path": str(image_path),
                    "relative_path": "train/1/sample.jpg",
                    "class_id": 1,
                    "sha256": "TEST",
                }
            ]
            schedule = build_training_schedule(rows, seed=26, epochs=2)
            transform, _ = build_transforms(440, 0.2)
            left = ManifestDataset(rows, transform, schedule)
            right = ManifestDataset(rows, transform, schedule)
            left.set_epoch(1)
            right.set_epoch(1)
            self.assertTrue(torch.equal(left[0][0], right[0][0]))
        finally:
            shutil.rmtree(str(directory))


if __name__ == "__main__":
    unittest.main()

