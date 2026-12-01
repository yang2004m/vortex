from __future__ import print_function

import shutil
import tempfile
import unittest
from pathlib import Path

from integrity import (
    EXPERIMENT_ROOT,
    TEMPORARY_ROOT,
    create_unique_directory,
    ensure_within,
    git_branch,
    git_status,
    tracked_diff_names,
)


class OutputSafetyTests(unittest.TestCase):
    def setUp(self):
        TEMPORARY_ROOT.mkdir(parents=True, exist_ok=True)
        self.directory = Path(
            tempfile.mkdtemp(prefix="output_safety_", dir=str(TEMPORARY_ROOT))
        )

    def tearDown(self):
        shutil.rmtree(str(self.directory))

    def test_path_escape_is_rejected(self):
        with self.assertRaises(RuntimeError):
            ensure_within(EXPERIMENT_ROOT.parent / "outside.txt", EXPERIMENT_ROOT)

    def test_existing_directory_is_never_reused(self):
        target = self.directory / "unique"
        create_unique_directory(target, self.directory)
        with self.assertRaises(FileExistsError):
            create_unique_directory(target, self.directory)

    def test_nested_allowed_path_is_accepted(self):
        target = self.directory / "nested" / "artifact.json"
        self.assertEqual(ensure_within(target, self.directory), target.resolve())

    def test_git_output_with_chinese_paths_is_decoded(self):
        self.assertEqual(git_branch(), "ppcam-experiment-expansion")
        self.assertIsInstance(git_status(), str)
        rows = tracked_diff_names()
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row["status"] == "D" for row in rows))


if __name__ == "__main__":
    unittest.main()
