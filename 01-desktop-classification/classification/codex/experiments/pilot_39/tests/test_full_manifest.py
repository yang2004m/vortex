import tempfile
import unittest
from pathlib import Path

import _bootstrap

from integrity import IntegrityError
from run_pilot_39_full import (
    build_dataset_manifest,
    create_unique_timestamp_directory,
    validate_full_parent,
)


def make_dataset(root):
    loc = root / "data" / "Aurora" / "loc_test"
    loc.mkdir(parents=True)
    box_path = root / "data" / "Aurora" / "box.txt"
    lines = []
    ordered_names = []
    for index in range(39):
        name = "image_{:02d}.jpg".format(index)
        ordered_names.append(name)
        (loc / name).write_bytes(b"not-decoded-test-image")
        gt_count = 1
        if 34 <= index <= 37:
            gt_count = 2
        elif index == 38:
            gt_count = 3
        coordinates = []
        for gt_index in range(gt_count):
            x1 = 10 + gt_index * 20
            coordinates.extend([x1, 10, x1 + 10, 20])
        lines.append(name + " " + " ".join(str(value) for value in coordinates))
    box_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ordered_names


class FullManifestTests(unittest.TestCase):
    def test_manifest_accepts_exact_39_39_45_and_preserves_order(self):
        with tempfile.TemporaryDirectory(dir=str(_bootstrap.TEMPORARY_DIR)) as directory:
            root = Path(directory)
            ordered_names = make_dataset(root)
            manifest = build_dataset_manifest(root)
            self.assertEqual(manifest["image_count"], 39)
            self.assertEqual(manifest["annotation_record_count"], 39)
            self.assertEqual(manifest["gt_count"], 45)
            self.assertEqual(manifest["single_gt_image_count"], 34)
            self.assertEqual(manifest["multi_gt_image_count"], 5)
            self.assertEqual(
                [item["filename"] for item in manifest["ordered_records"]],
                ordered_names,
            )

    def test_manifest_rejects_extra_or_missing_file(self):
        with tempfile.TemporaryDirectory(dir=str(_bootstrap.TEMPORARY_DIR)) as directory:
            root = Path(directory)
            make_dataset(root)
            extra = root / "data" / "Aurora" / "loc_test" / "extra.jpg"
            extra.write_bytes(b"extra")
            with self.assertRaises(IntegrityError):
                build_dataset_manifest(root)

    def test_empty_full_parent_allowed_and_unique_child_created(self):
        with tempfile.TemporaryDirectory(dir=str(_bootstrap.TEMPORARY_DIR)) as directory:
            full_root = Path(directory) / "outputs" / "full"
            full_root.mkdir(parents=True)
            self.assertEqual(validate_full_parent(full_root), full_root.resolve())
            created = create_unique_timestamp_directory(full_root, "20260716_180000_000001")
            self.assertTrue(created.is_dir())
            self.assertEqual(created.parent, full_root.resolve())

    def test_nonempty_parent_and_existing_timestamp_rejected(self):
        with tempfile.TemporaryDirectory(dir=str(_bootstrap.TEMPORARY_DIR)) as directory:
            full_root = Path(directory) / "outputs" / "full"
            full_root.mkdir(parents=True)
            existing = full_root / "20260716_180000_000001"
            existing.mkdir()
            with self.assertRaises(IntegrityError):
                validate_full_parent(full_root)
            with self.assertRaises(IntegrityError):
                create_unique_timestamp_directory(full_root, existing.name)


if __name__ == "__main__":
    unittest.main()

