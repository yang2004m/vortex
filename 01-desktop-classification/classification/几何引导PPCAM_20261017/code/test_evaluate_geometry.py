"""CPU postprocessing checks; no training, checkpoint loading, or CUDA."""
from __future__ import annotations

import json
import csv
from pathlib import Path
import tempfile
import unittest
import sys

import numpy as np

import evaluate_geometry as ev


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.matcher = ev.load_legacy(Path(__file__).resolve().parents[2])

    def test_all_eight_connected_components(self):
        value = np.zeros((8, 8), dtype=np.float32)
        value[1, 1] = value[2, 2] = 0.2
        value[6, 6] = 0.9
        predictions = self.old.component_boxes(value, 0.2)
        self.assertEqual([row["box"] for row in predictions], [[1., 1., 3., 3.], [6., 6., 7., 7.]])

    def test_strict_half_iou_excludes_match(self):
        value = np.zeros((4, 4), dtype=np.float32)
        value[0:2, 0:2] = 1
        # Prediction area4 fully inside GT area8 -> exact IoU=.5, excluded.
        result = self.old.evaluate_map(value, [[0, 0, 4, 2]], .2, .5, self.matcher)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))

    def test_single_prediction_cannot_match_two_gt(self):
        value = np.zeros((4, 4), dtype=np.float32)
        value[:2, :2] = 1
        result = self.old.evaluate_map(value, [[0, 0, 2, 2], [0, 0, 2, 2]], .2, .5, self.matcher)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 1))

    def test_constant_map_empty_and_gate_preserves_fn(self):
        normalized = self.old.minmax_normalize(np.full((4, 4), 9., dtype=np.float32))
        self.assertTrue(np.array_equal(normalized, np.zeros((4, 4))))
        result = self.old.evaluate_map(normalized, [[0, 0, 2, 2]], .2, .5, self.matcher)
        gate = ev.gated_metrics(result, 0, 1)
        self.assertEqual((gate["tp"], gate["fp"], gate["fn"], gate["prediction_count"]), (0, 0, 1, 0))

    def test_negative_f1_is_undefined(self):
        result = ev.negative_summary([dict(id="a", prediction_count=3, pred_cls=1, vortex_probability=.8),
                                      dict(id="b", prediction_count=0, pred_cls=0, vortex_probability=.1)])
        self.assertIsNone(result["localization_f1"])
        self.assertIsNone(result["localization_recall"])
        self.assertEqual(result["fp_per_image"], 1.5)
        self.assertEqual(result["empty_prediction_rate"], .5)
        self.assertEqual(result["classifier_fpr"], .5)

    def test_classification_f1_not_localization(self):
        rows = [dict(label=0, pred_cls=0), dict(label=0, pred_cls=1),
                dict(label=1, pred_cls=1), dict(label=1, pred_cls=1)]
        summary = ev.classification_summary(rows)
        self.assertEqual(summary["accuracy"], .75)
        self.assertEqual(summary["vortex_precision"], 2 / 3)
        self.assertEqual(summary["vortex_recall"], 1.)
        self.assertAlmostEqual(summary["vortex_f1"], .8)

    def test_uniform_selection_uses_only_paths(self):
        records = [dict(path=str(Path("/tmp") / f"{i:02}.png"), arbitrary_effect=100 - i) for i in reversed(range(39))]
        selection = ev.uniform_cases(records)
        expected = [0, 8, 15, 23, 30, 38]
        self.assertEqual([int(Path(row["path"]).stem) for row in selection], expected)
        self.assertEqual(selection, ev.uniform_cases(list(reversed(records))))

    def test_safe_writer_rejects_nonfinite_and_freeze_conflict(self):
        allowed = Path(__file__).resolve().parents[1] / "checks"
        allowed.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=allowed, prefix="eval_test_") as temporary:
            self.assertTrue(Path(temporary).resolve().is_relative_to(allowed.resolve()))
            path = Path(temporary) / "result.json"
            ev.freeze(path, {"a": 1})
            ev.freeze(path, {"a": 1})
            with self.assertRaises(RuntimeError):
                ev.freeze(path, {"a": 2})
            with self.assertRaises(ValueError):
                ev.write_json(Path(temporary) / "bad.json", {"x": float("nan")})
        with self.assertRaises(ValueError):
            ev.require_finite({"nested": [np.array([float("inf")])]})

    def test_output_path_containment(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(ev.assert_inside(root, root / "results"), root / "results")
        with self.assertRaises(ValueError):
            ev.assert_inside(root, root.parent / "outside")

    def test_bundle_contract_rejects_wrong_native_grid(self):
        class ArrayTensor:
            def __init__(self, shape): self.array = np.zeros(shape, dtype=np.float32)
            def detach(self): return self
            def float(self): return self
            def cpu(self): return self
            def numpy(self): return self.array
        bundle = dict(maps_native={name: ArrayTensor((1, 1, 20, 20)) for name in ev.MAP_ORDER},
                      maps={name: ArrayTensor((1, 1, 440, 440)) for name in ev.MAP_ORDER},
                      geometry_full=ArrayTensor((1, 5, 440, 440)),
                      geometry_targets=ArrayTensor((1, 5, 20, 20)), geometry_pred=ArrayTensor((1, 5, 20, 20)))
        arrays = ev.bundle_arrays(bundle)
        self.assertEqual(arrays["native__M3_PSA_x_SAF"].shape, (20, 20))
        self.assertEqual(arrays["geometry_full"].shape, (5, 440, 440))
        bundle["maps_native"][ev.MAP_ORDER[0]] = ArrayTensor((1, 1, 21, 21))
        with self.assertRaises(RuntimeError):
            ev.bundle_arrays(bundle)

    def test_frozen_input_counts_and_manifest(self):
        root = Path(__file__).resolve().parents[1]
        config = ev.read_json(root / "config.json")
        val, loc, negatives, signatures = ev.input_records(root.parent, self.old, config)
        self.assertEqual((len(val), len(loc), sum(len(row["boxes"]) for row in loc), len(negatives)), (1095, 39, 45, 40))
        self.assertEqual({int(row["label"]) for row in negatives}, {0})
        ev.verify_signatures(signatures)
        # Ensure the exact legacy box file is the only spatial GT source.
        self.assertIn(str((root.parent / "data" / "Aurora" / "box.txt").resolve()), signatures)

    def test_validation_pixels_bound_to_completed_training(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "results" / "input_manifest.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            trained = list(csv.DictReader(handle))
        current = [dict(group="classification", path=row["absolute_path"], label=int(row["class_id"]),
                        bytes=int(row["size_bytes"]), sha256=row["sha256"]) for row in trained if row["split"] == "val"]
        digest = ev.read_json(root / "config.json")["expected_data_sha256"]
        ev.verify_training_validation_manifest(path, current, digest)
        modified = [dict(row) for row in current]
        modified[0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "pixels/label"):
            ev.verify_training_validation_manifest(path, modified, digest)
        with self.assertRaisesRegex(RuntimeError, "digest changed"):
            ev.verify_training_validation_manifest(path, current, "0" * 64)


def render_smoke():
    """Synthetic-only CPU rendering fixture, deliberately outside real results."""
    from PIL import Image
    root = Path(__file__).resolve().parents[1] / "checks" / "synthetic_plate_export_gate_smoke"
    root.mkdir(parents=True, exist_ok=True)
    old, _ = ev.load_legacy(Path(__file__).resolve().parents[2])
    yy, xx = np.mgrid[:440, :440]
    pixels = np.exp(-((np.hypot(xx - 220, yy - 220) - 90) / 7) ** 2).astype(np.float32)
    path = root / "SYNTHETIC_ONLY_NOT_EXPERIMENT.png"
    Image.fromarray(np.uint8(pixels * 255)).save(path)
    record = dict(path=str(path), filename=path.name)
    identifier = old.case_id(record)
    for name in ev.PRIMARY_NAMES:
        directory = root / "results" / "evaluation" / name / "localization" / "cache"
        directory.mkdir(parents=True, exist_ok=True)
        targets = np.zeros((5, 20, 20), dtype=np.float32)
        targets[0] = .5; targets[1] = .5
        full = np.zeros((5, 440, 440), dtype=np.float32); full[0] = pixels
        arrays = dict(geometry_full=full, geometry_targets=targets)
        arrays.update({"normalized__" + key: pixels for key in ev.MAP_ORDER})
        np.savez_compressed(directory / (identifier + ".npz"), **arrays)
        ev.write_json(directory / (identifier + ".json"), dict(vortex_probability=.75, gt_boxes=[[110., 110., 330., 330.]]))
    manifest = ev.render_case_plates(root, [record], old)
    assert len(manifest) == 4 and all(Path(row["path"]).exists() for row in manifest)
    print(json.dumps({"status": "rendered_synthetic_only", "files": manifest}, ensure_ascii=False))


if __name__ == "__main__":
    if "--render-smoke" in sys.argv:
        render_smoke()
    else:
        unittest.main(verbosity=2)
