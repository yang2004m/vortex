import tempfile
import unittest
from pathlib import Path

import _bootstrap

from localization_protocol import parse_box_file, select_gt_records


class BoxParserTests(unittest.TestCase):
    def test_reads_every_box_and_preserves_gt_order(self):
        with tempfile.TemporaryDirectory(dir=str(_bootstrap.TEMPORARY_DIR)) as directory:
            path = Path(directory) / "boxes.txt"
            path.write_text(
                "a.jpg 0 1 2 3 4 5 6 7\n"
                "b.jpg 8 9 10 11\n",
                encoding="utf-8",
            )
            records = parse_box_file(path)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["boxes"], [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]])
            selected = select_gt_records(records, ["b.jpg", "a.jpg"])
            self.assertEqual([item["filename"] for item in selected], ["b.jpg", "a.jpg"])

    def test_rejects_incomplete_box(self):
        with tempfile.TemporaryDirectory(dir=str(_bootstrap.TEMPORARY_DIR)) as directory:
            path = Path(directory) / "bad.txt"
            path.write_text("a.jpg 0 1 2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_box_file(path)


if __name__ == "__main__":
    unittest.main()

