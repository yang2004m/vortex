"""CPU-only contracts for frozen morphology evaluation; no training occurs."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

import evaluate_morphology as evaluation

ROOT = Path(__file__).resolve().parents[1]


def minmax(value):
    value = np.asarray(value, dtype=np.float32)
    return np.zeros_like(value) if value.max() <= value.min() else (value - value.min()) / (value.max() - value.min())


def fake_bundle(side=20):
    native = torch.linspace(0, 1, side * side).reshape(1, 1, side, side)
    resized = torch.nn.functional.interpolate(native, size=(440, 440), mode="bilinear", align_corners=False)
    return dict(logits=torch.tensor([[0.0, 1.0]]), maps_native={name: native.clone() for name in evaluation.MAP_ORDER},
                maps={name: resized.clone() for name in evaluation.MAP_ORDER}, arc_logits80=torch.zeros(1, 1, 80, 80))


def cached_arrays(side=20):
    arrays = evaluation.bundle_arrays(fake_bundle(side))
    for name in evaluation.MAP_ORDER:
        arrays["normalized__" + name] = minmax(arrays["resized__" + name])
    return arrays


class FakeModel:
    def __init__(self, side=20):
        self.side, self.calls = side, 0

    def forward_bundle(self, tensor, return_maps=True):
        self.calls += 1
        return fake_bundle(self.side)

    def forward_logits(self, tensor):
        self.calls += 1
        return torch.tensor([[0.0, 1.0]]).repeat(len(tensor), 1)


class InjectedInterruption(RuntimeError):
    pass


def interrupt_at(boundary, occurrence=1):
    seen = 0
    def hook(current):
        nonlocal seen
        if current == boundary:
            seen += 1
            if seen == occurrence:
                raise InjectedInterruption("injected crash at " + boundary)
    return hook


class EvaluationContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.old, cls.matcher = evaluation.load_legacy(ROOT.parent)
        (ROOT / "checks").mkdir(exist_ok=True)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="eval_cpu_", dir=ROOT / "checks")
        self.directory = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def record(self, date, index=0):
        path = self.directory / (date + f"_{index}_极光.png")
        path.write_bytes(b"fixed-pixel-placeholder-" + str(index).encode())
        return dict(path=str(path.resolve()), filename=path.name, boxes=[[0, 0, 100, 100]])

    def test_exact_iou_strict_threshold_and_continuous_coordinates(self):
        predictions = [dict(component_id=1, box=[0.0, 0.0, 1.0, 1.0])]
        boxes = [[0.0, 0.0, 2.0, 1.0]]
        self.assertEqual(float(self.matcher.iou_fraction(predictions[0]["box"], boxes[0])), 0.5)
        self.assertEqual(self.matcher.deterministic_match(predictions, boxes, 0.5), [])
        self.assertEqual(len(self.matcher.deterministic_match(predictions, [[0, 0, 1.999, 1]], 0.5)), 1)

    def test_matching_maximum_cardinality_before_iou(self):
        # A greedy GT0->pred0 takes its highest IoU and leaves GT1 unmatched.
        predictions = [dict(component_id=1, box=[1, 0, 11, 10]), dict(component_id=2, box=[-2, 0, 8, 10])]
        boxes = [[0, 0, 10, 10], [2, 0, 12, 10]]
        matches = self.matcher.deterministic_match(predictions, boxes, 0.5)
        self.assertEqual(len(matches), 2)
        self.assertEqual({row["component_id"] for row in matches}, {1, 2})
        self.assertEqual({row["gt_index"] for row in matches}, {0, 1})
        self.assertEqual(len(self.matcher.deterministic_match(predictions[:1], boxes, 0.5)), 1)

    def test_all_components_eight_connectivity_minimum_one(self):
        image = np.zeros((8, 8), dtype=np.float32)
        image[0, 0] = image[1, 1] = image[7, 7] = 0.2
        predictions = self.old.component_boxes(image, 0.2)
        self.assertEqual(len(predictions), 2)
        self.assertEqual(sorted(row["component_area_pixels"] for row in predictions), [1, 2])
        self.assertEqual(predictions[-1]["box"], [7.0, 7.0, 8.0, 8.0])

    def test_native_twenty_and_eighty_are_both_legal(self):
        for side in (20, 80):
            arrays = cached_arrays(side)
            hashes = evaluation.validate_arrays(arrays, self.old)
            self.assertEqual(arrays["native__M3_PSA_x_SAF"].shape, (side, side))
            self.assertEqual(len(hashes), 13)
        bundle = fake_bundle(21)
        with self.assertRaisesRegex(RuntimeError, "grid"):
            evaluation.bundle_arrays(bundle)

    def test_maps_and_optional_arc_reject_nonfinite(self):
        bundle = fake_bundle()
        bundle["maps_native"][evaluation.MAP_ORDER[0]][0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            evaluation.bundle_arrays(bundle)
        bundle = fake_bundle()
        bundle["arc_logits80"][0, 0, 0, 0] = float("inf")
        with self.assertRaisesRegex(RuntimeError, "Non-finite arc"):
            evaluation.bundle_arrays(bundle)

    def test_negative_f1_and_recall_are_null(self):
        rows = [dict(id="n0", prediction_count=3, pred_cls=1, vortex_probability=0.8),
                dict(id="n1", prediction_count=0, pred_cls=0, vortex_probability=0.1)]
        result = evaluation.negative_summary(rows)
        self.assertIsNone(result["f1"])
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["localization_f1"])
        self.assertIsNone(result["localization_recall"])
        self.assertEqual(result["fp_per_image"], 1.5)
        self.assertIn('"localization_f1":null', evaluation.canonical(result))

    def test_fold_disjoint_coverage_and_date_grouping(self):
        records = [self.record("20050101"), self.record("20050102"), self.record("20050103", 0), self.record("20050103", 1)]
        folds = evaluation.make_folds(list(reversed(records)))
        self.assertEqual(len(folds["development_ids"]), 2)
        self.assertEqual(len(folds["confirmation_ids"]), 2)
        self.assertFalse(set(folds["development_ids"]) & set(folds["confirmation_ids"]))
        broken = copy.deepcopy(folds)
        broken["confirmation_ids"].append(broken["development_ids"][0])
        with self.assertRaises(RuntimeError):
            evaluation.validate_folds(broken, [evaluation.case_id(row) for row in records])
        broken = copy.deepcopy(folds)
        broken["confirmation_ids"].pop()
        with self.assertRaises(RuntimeError):
            evaluation.validate_folds(broken, [evaluation.case_id(row) for row in records])

    def test_unicode_cache_roundtrip_and_tamper_rejected(self):
        cache = self.directory / "中文缓存"
        expected = dict(id="case", path="source", checkpoint_sha256="fixed", selected_class=1)
        meta = dict(expected, logits=[0.0, 1.0], pred_cls=1, vortex_probability=float(np.exp(1) / (1 + np.exp(1))))
        saved = evaluation.save_map_cache(cache, "case", meta, cached_arrays(80), self.old)
        actual, arrays = evaluation.load_map_cache(cache, "case", expected, self.old)
        self.assertEqual(actual["npz_sha256"], saved["npz_sha256"])
        self.assertEqual(arrays["native__M0_SAF_only"].shape, (80, 80))
        original = (cache / "case.npz").read_bytes()
        with self.assertRaisesRegex(RuntimeError, "identity"):
            evaluation.load_map_cache(cache, "case", dict(expected, checkpoint_sha256="other"), self.old)
        with (cache / "case.npz").open("ab") as handle:
            handle.write(b"tamper")
        with self.assertRaisesRegex(RuntimeError, "SHA256"):
            evaluation.load_map_cache(cache, "case", expected, self.old)
        with self.assertRaisesRegex(RuntimeError, "overwrite"):
            evaluation.save_map_cache(cache, "case", meta, cached_arrays(80), self.old)
        self.assertEqual((cache / "case.npz").read_bytes(), original + b"tamper")

    def test_array_hash_and_normalization_tamper_rejected(self):
        arrays = cached_arrays()
        hashes = evaluation.validate_arrays(arrays, self.old)
        arrays["native__M0_SAF_only"][0, 0] += 0.01
        with self.assertRaisesRegex(RuntimeError, "SHA256"):
            evaluation.validate_arrays(arrays, self.old, hashes)
        arrays = cached_arrays()
        arrays["normalized__M0_SAF_only"][0, 0] = 0.5
        with self.assertRaisesRegex(RuntimeError, "normalization"):
            evaluation.validate_arrays(arrays, self.old)

    def test_development_only_never_loads_confirmation_pixels(self):
        records = [self.record("20050101"), self.record("20050102"), self.record("20050103")]
        folds = evaluation.make_folds(records)
        loaded = []
        def load(path, size):
            loaded.append(evaluation.case_id(dict(path=path)))
            return np.zeros((440, 440), dtype=np.float32), [440, 440]
        old = SimpleNamespace(load_grayscale=load, pixels_to_tensor=self.old.pixels_to_tensor,
                              scale_boxes=self.old.scale_boxes, minmax_normalize=self.old.minmax_normalize,
                              evaluate_map=self.old.evaluate_map, pooled_metrics=self.old.pooled_metrics)
        identity = dict(name="test", arm="highres", stage="screen", seed=2026, checkpoint_sha256="fixed")
        model = FakeModel(80)
        summaries = evaluation.localization(model, records, self.directory / "screen", old, self.matcher, "cpu", identity, folds, confirmation_open=False)
        self.assertEqual(set(loaded), set(folds["development_ids"]))
        self.assertEqual(model.calls, 2)
        self.assertEqual(len(summaries), 24)
        for row in summaries:
            if row["fold"] in {"confirmation", "all"}:
                self.assertEqual(row["status"], "withheld")
                self.assertIsNone(row["f1"])
                self.assertIsNone(row["tp"])
            else:
                self.assertEqual(row["status"], "evaluated")
                self.assertEqual(row["image_count"], 2)

    def test_confirmation_requires_locked_plan_and_matching_checkpoint(self):
        self.assertEqual(evaluation.confirmation_policy(self.directory, "source"), (False, None))
        with self.assertRaisesRegex(RuntimeError, "selection"):
            evaluation.confirmation_policy(self.directory, "confirmation")
        selection = dict(status="locked", locked=True, selection_scope="development", candidate_arms=["highres"], diagnostic_arm="highres",
                         screen_checkpoint_sha256={"highres": "fixed"}, confirmation_plan=[dict(arm="highres", seed=2026, stage="confirmation")])
        evaluation.write_json(self.directory / "results/selection.json", selection)
        self.assertTrue(evaluation.confirmation_policy(self.directory, "confirmation", "highres", 2026, "fixed")[0])
        with self.assertRaisesRegex(RuntimeError, "absent"):
            evaluation.confirmation_policy(self.directory, "confirmation", "c4", 2026, "fixed")
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            evaluation.confirmation_policy(self.directory, "confirmation", "highres", 2026, "other")
        with self.assertRaisesRegex(RuntimeError, "mechanism object"):
            evaluation.confirmation_policy(self.directory, "mechanism_alpha_0", "c4", 2026, "fixed", 0)

    def test_nonmechanism_override_rejected_before_preparation_or_model_loading(self):
        for stage in ("source", "screen", "confirmation", "dev", "stage1", "stage2"):
            for alpha in (0, .75):
                with self.subTest(stage=stage, alpha=alpha):
                    with mock.patch.object(evaluation, "prepare_inputs", side_effect=AssertionError("preparation reached")) as prepare:
                        with mock.patch.object(evaluation, "import_file", side_effect=AssertionError("model import reached")) as load:
                            with self.assertRaisesRegex(RuntimeError, "only for a fixed mechanism"):
                                evaluation.evaluate_checkpoint(self.directory, self.directory / "missing.pt", "test", stage,
                                                               "highres", 2026, device="cpu", strength_override=alpha)
                            prepare.assert_not_called()
                            load.assert_not_called()
                    with self.assertRaisesRegex(RuntimeError, "only for a fixed mechanism"):
                        evaluation.confirmation_policy(self.directory, stage, "highres", 2026, "fixed", alpha)

    def test_mechanism_locked_seed_weight_and_exact_stage_alpha(self):
        selection = dict(status="locked", locked=True, selection_scope="development", diagnostic_arm="highres",
                         screen_checkpoint_sha256={"highres": "fixed"}, confirmation_plan=[])
        evaluation.write_json(self.directory / "results/selection.json", selection)
        for stage, alpha in (("mechanism_alpha_0p0", 0), ("mechanism_alpha_0p25", .25),
                             ("mechanism_alpha_0p5", .5), ("mechanism_alpha_0p75", .75)):
            self.assertTrue(evaluation.confirmation_policy(self.directory, stage, "highres", 2026, "fixed", alpha)[0])
        for stage, seed, checkpoint, alpha, reason in (
                ("mechanism_alpha_0p5", 26, "fixed", .5, "seed 2026"),
                ("mechanism_alpha_0p5", 2026, "other", .5, "checkpoint"),
                ("mechanism_alpha_0p5", 2026, "fixed", .25, "alpha"),
                ("mechanism_alpha_0p1", 2026, "fixed", .1, "fixed preregistered"),
                ("mechanism_alpha_0p5", 2026, "fixed", None, "fixed preregistered"),
                ("mechanism_alpha_0p5", 2026, "fixed", float("nan"), "alpha")):
            with self.subTest(stage=stage, seed=seed, checkpoint=checkpoint, alpha=alpha):
                with self.assertRaisesRegex(RuntimeError, reason):
                    evaluation.confirmation_policy(self.directory, stage, "highres", seed, checkpoint, alpha)
        del selection["screen_checkpoint_sha256"]["highres"]
        evaluation.write_json(self.directory / "results/selection.json", selection)
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            evaluation.confirmation_policy(self.directory, "mechanism_alpha_0p5", "highres", 2026, "fixed", .5)

    def _fake_old(self):
        return SimpleNamespace(load_grayscale=lambda path, size: (np.zeros((440, 440), dtype=np.float32), [440, 440]),
                               pixels_to_tensor=self.old.pixels_to_tensor, scale_boxes=self.old.scale_boxes,
                               minmax_normalize=self.old.minmax_normalize, evaluate_map=self.old.evaluate_map,
                               pooled_metrics=self.old.pooled_metrics)

    def test_classification_transaction_recovers_every_first_and_later_batch_boundary(self):
        records = [dict(self.record("20050101"), label=0), dict(self.record("20050102"), label=1)]
        identity = dict(name="classification", checkpoint_sha256="fixed")
        boundaries = ("after_journal", "after_publish:0", "after_publish:1", "before_archive")
        for occurrence in (1, 2):
            for number, boundary in enumerate(boundaries):
                with self.subTest(batch=occurrence, boundary=boundary):
                    directory = self.directory / f"classification_{occurrence}_{number}"
                    with self.assertRaises(InjectedInterruption):
                        evaluation.classify(FakeModel(), records, directory, self._fake_old(), "cpu", identity,
                                            batch_size=1, fault_hook=interrupt_at(boundary, occurrence))
                    self.assertTrue((directory / ".transactions/pending.json").exists())
                    model = FakeModel()
                    rows, summary = evaluation.classify(model, records, directory, self._fake_old(), "cpu", identity, batch_size=1)
                    self.assertEqual(len(rows), 2)
                    self.assertEqual(summary["correct_count"], 1)
                    # The interrupted batch was committed from staged bytes.
                    self.assertEqual(model.calls, 2 - occurrence)
                    self.assertFalse((directory / ".transactions/pending.json").exists())
                    self.assertEqual(len(list((directory / ".transactions/committed").glob("*.json"))), 2)
                    self.assertEqual(evaluation.read_json(directory / "predictions_sha256.json")["sha256"], evaluation.sha(directory / "predictions.json"))

    def test_localization_transaction_recovers_npz_metadata_and_index_boundaries(self):
        records = [self.record("20050101")]
        folds = evaluation.make_folds(records)
        identity = dict(name="localization", arm="highres", stage="screen", seed=2026, checkpoint_sha256="fixed")
        boundaries = ("after_journal", "after_publish:0", "after_publish:1", "after_publish:2", "before_archive")
        for number, boundary in enumerate(boundaries):
            with self.subTest(boundary=boundary):
                directory = self.directory / f"localization_{number}"
                with self.assertRaises(InjectedInterruption):
                    evaluation.localization(FakeModel(), records, directory, self._fake_old(), self.matcher, "cpu", identity,
                                            folds, confirmation_open=False, fault_hook=interrupt_at(boundary))
                model = FakeModel()
                rows = evaluation.localization(model, records, directory, self._fake_old(), self.matcher, "cpu", identity, folds, confirmation_open=False)
                self.assertEqual(model.calls, 0)
                self.assertEqual(len(rows), 24)
                self.assertFalse((directory / ".transactions/pending.json").exists())
                index = evaluation.read_json(directory / "cache_index.json")
                identifier = evaluation.case_id(records[0])
                self.assertEqual(index[identifier]["json_sha256"], evaluation.sha(directory / "cache" / (identifier + ".json")))
                self.assertEqual(index[identifier]["npz_sha256"], evaluation.sha(directory / "cache" / (identifier + ".npz")))

    def test_later_localization_image_recovers_with_existing_index(self):
        records = [self.record("20050101"), self.record("20050102")]
        folds = evaluation.make_folds(records)
        identity = dict(name="localization", arm="highres", stage="screen", seed=2026, checkpoint_sha256="fixed")
        for number, boundary in enumerate(("after_journal", "after_publish:0", "after_publish:1", "after_publish:2", "before_archive")):
            with self.subTest(boundary=boundary):
                directory = self.directory / f"later_localization_{number}"
                with self.assertRaises(InjectedInterruption):
                    evaluation.localization(FakeModel(), records, directory, self._fake_old(), self.matcher, "cpu", identity,
                                            folds, confirmation_open=False, fault_hook=interrupt_at(boundary, 2))
                model = FakeModel()
                evaluation.localization(model, records, directory, self._fake_old(), self.matcher, "cpu", identity, folds, confirmation_open=False)
                self.assertEqual(model.calls, 0)
                self.assertEqual(len(evaluation.read_json(directory / "cache_index.json")), 2)

    def test_transaction_rejects_modified_or_deleted_old_target_before_any_publish(self):
        for mode in ("modified", "deleted"):
            with self.subTest(mode=mode):
                directory = self.directory / ("old_target_" + mode)
                directory.mkdir()
                first, second = directory / "first.json", directory / "second.json"
                first.write_bytes(b"old first")
                second.write_bytes(b"old second")
                with self.assertRaises(InjectedInterruption):
                    evaluation.commit_files(directory, "binding", {first: b"new first", second: b"new second"}, interrupt_at("after_journal"))
                if mode == "modified":
                    first.write_bytes(b"tampered old first")
                else:
                    first.unlink()
                with self.assertRaisesRegex(RuntimeError, "target SHA256 mismatch"):
                    evaluation.recover_transaction(directory, "binding")
                self.assertEqual(second.read_bytes(), b"old second")
                self.assertEqual(first.exists(), mode == "modified")

    def test_transaction_rejects_changed_journal_staged_and_published_payloads(self):
        identity = dict(name="classification", checkpoint_sha256="fixed")
        record = dict(self.record("20050101"), label=1)
        for mode in ("journal", "staged", "published", "identity"):
            with self.subTest(mode=mode):
                directory = self.directory / mode
                boundary = "after_publish:0" if mode == "published" else "after_journal"
                with self.assertRaises(InjectedInterruption):
                    evaluation.classify(FakeModel(), [record], directory, self._fake_old(), "cpu", identity,
                                        fault_hook=interrupt_at(boundary))
                pending = directory / ".transactions/pending.json"
                journal = evaluation.read_json(pending)
                if mode == "journal":
                    journal["body"]["entries"][0]["sha256"] = "f" * 64
                    evaluation.write_json(pending, journal)
                elif mode in {"staged", "published"}:
                    target = Path(journal["body"]["entries"][0]["staged" if mode == "staged" else "target"])
                    with target.open("ab") as handle:
                        handle.write(b"tamper")
                    tampered = target.read_bytes()
                binding = "wrong" if mode == "identity" else evaluation.value_sha(identity)
                with self.assertRaisesRegex(RuntimeError, "mismatch"):
                    evaluation.recover_transaction(directory, binding)
                self.assertTrue(pending.exists())
                if mode in {"staged", "published"}:
                    self.assertEqual(target.read_bytes(), tampered)

    def test_unsigned_orphan_cache_still_rejected_and_preserved(self):
        record = self.record("20050101")
        folds = evaluation.make_folds([record])
        directory = self.directory / "unsigned_orphan"
        identifier = evaluation.case_id(record)
        orphan = directory / "cache" / (identifier + ".npz")
        orphan.parent.mkdir(parents=True)
        orphan.write_bytes(b"untrusted")
        identity = dict(name="localization", arm="highres", stage="screen", seed=2026, checkpoint_sha256="fixed")
        with self.assertRaisesRegex(RuntimeError, "orphaned"):
            evaluation.localization(FakeModel(), [record], directory, self._fake_old(), self.matcher, "cpu", identity, folds, confirmation_open=False)
        self.assertEqual(orphan.read_bytes(), b"untrusted")

    def test_freeze_refuses_changed_output_and_escape(self):
        path = self.directory / "identity.json"
        evaluation.freeze(path, dict(checkpoint="first"))
        with self.assertRaisesRegex(RuntimeError, "preserve"):
            evaluation.freeze(path, dict(checkpoint="second"))
        self.assertEqual(evaluation.read_json(path), dict(checkpoint="first"))
        with self.assertRaises(ValueError):
            evaluation.assert_inside(self.directory, self.directory.parent / "escape")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EvaluationContracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = dict(status="passed" if result.wasSuccessful() else "failed", cpu_only=True, gpu_training=False,
                  tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                  evaluator_sha256=evaluation.sha(Path(evaluation.__file__)),
                  tests_sha256=evaluation.sha(Path(__file__)), torch_version=str(torch.__version__),
                  map_evaluator_sha256=evaluation.MAP_SOURCE_SHA, matcher_sha256=evaluation.MATCHER_SOURCE_SHA,
                  fault_injection=dict(classification_first_and_later_batches=8, localization_first_and_later_image_boundaries=10,
                                       tamper_cases=6, unsigned_orphan_rejected=True,
                                       boundaries=["after_journal", "after_publish:0", "after_publish:1", "after_publish:2", "before_archive"]),
                  mechanism_checks="seed2026, locked screen checkpoint, diagnostic arm, exact fixed stage/alpha; wrong/missing/nonfinite rejected; all nonmechanism overrides rejected before preparation/model import")
    evaluation.write_json(ROOT / "checks/evaluation_cpu_tests.json", report)
    raise SystemExit(0 if result.wasSuccessful() else 1)
