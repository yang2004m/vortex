import tempfile
import unittest
from pathlib import Path

import _bootstrap

from integrity import (
    AUTHORIZED_TRACKED_DELETIONS,
    EXPECTED_BRANCH,
    IntegrityError,
    compare_hash_manifests,
    ensure_within,
    hash_manifest,
    parse_porcelain_z,
    safe_output_path,
    validate_git_state,
)


class IntegrityTests(unittest.TestCase):
    def authorized_state(self):
        return {
            "branch": EXPECTED_BRANCH,
            "tracked_records": [
                {"status": " D", "path": path}
                for path in AUTHORIZED_TRACKED_DELETIONS
            ],
        }

    def test_exact_authorized_tracked_state_is_accepted(self):
        self.assertTrue(validate_git_state(self.authorized_state()))

    def test_unknown_or_staged_change_is_rejected(self):
        state = self.authorized_state()
        state["tracked_records"].append({"status": " M", "path": "VIT/models/Deit.py"})
        with self.assertRaises(IntegrityError):
            validate_git_state(state)
        staged = self.authorized_state()
        staged["tracked_records"][0]["status"] = "D "
        with self.assertRaises(IntegrityError):
            validate_git_state(staged)

    def test_porcelain_z_handles_chinese_path(self):
        parsed = parse_porcelain_z(" D 中文文件.md\0".encode("utf-8"))
        self.assertEqual(parsed, [{"status": " D", "path": "中文文件.md"}])

    def test_path_guard_rejects_sibling_escape(self):
        with tempfile.TemporaryDirectory(dir=str(_bootstrap.TEMPORARY_DIR)) as directory:
            root = Path(directory) / "allowed"
            root.mkdir()
            self.assertEqual(ensure_within(root / "inside.txt", root), (root / "inside.txt").resolve())
            with self.assertRaises(IntegrityError):
                ensure_within(root / ".." / "outside.txt", root)
            with self.assertRaises(IntegrityError):
                safe_output_path(root, "../outside.txt")

    def test_hash_manifest_detects_change(self):
        with tempfile.TemporaryDirectory(dir=str(_bootstrap.TEMPORARY_DIR)) as directory:
            path = Path(directory) / "input.bin"
            path.write_bytes(b"before")
            before = hash_manifest([("input", path)])
            path.write_bytes(b"after")
            after = hash_manifest([("input", path)])
            equal, differences = compare_hash_manifests(before, after)
            self.assertFalse(equal)
            self.assertTrue(differences)


if __name__ == "__main__":
    unittest.main()

