"""Boundary checks for the bridge engine; no real images or formal updates."""
from __future__ import annotations
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import transfer_engine as engine


def scratch():
    directory = (engine.ROOT / "results/test_scratch").resolve()
    if not directory.is_relative_to(engine.ROOT.resolve()):
        raise ValueError("Scratch cleanup must remain within project")
    directory.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=directory)


def pred(box, score=.8):
    return dict(zip(("x1", "y1", "x2", "y2"), box), score=score)


class CoordinateAndEvaluationTests(unittest.TestCase):
    def test_non_square_coordinate_roundtrip_and_boundary(self):
        native = [[0., 0., 901., 317.], [8.5, 6.25, 360.75, 109.5]]
        resized = engine.scale_boxes(native, 901, 317)
        np.testing.assert_allclose(resized[0], [0, 0, 224, 224])
        np.testing.assert_allclose(engine.scale_boxes(resized, 901, 317, inverse=True), native)
        self.assertEqual(engine.original_predictions([], 901, 317), [])

    def test_one_to_one_duplicate_prediction_is_fp(self):
        result = engine.match_one_to_one([pred([0, 0, 10, 10]), pred([0, 0, 10, 10])], [[0, 0, 10, 10]])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))
        self.assertEqual(len({m["gt_index"] for m in result["matches"]}), 1)

    def test_matching_maximizes_cardinality_before_iou(self):
        # Max total raw IoU would select only (p0,g0), since .99 > .45+.45.
        overlaps = np.array([[.99, .45], [.45, .0]])
        with patch.object(engine, "iou_matrix", return_value=overlaps):
            result = engine.match_one_to_one([pred([0, 0, 1, 1])] * 2, [[0, 0, 1, 1]] * 2, .4)
        self.assertEqual(result["tp"], 2)
        self.assertEqual({(m["prediction_index"], m["gt_index"]) for m in result["matches"]}, {(0, 1), (1, 0)})

    def test_strict_threshold_equality_does_not_match(self):
        result = engine.match_one_to_one([pred([0, 0, 10, 10])], [[0, 0, 20, 10]], .5)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))

    def test_negative_only_and_empty_f1_are_null(self):
        negative = engine.match_one_to_one([pred([0, 0, 10, 10])], [])
        self.assertEqual(negative["fp"], 1)
        self.assertIsNone(engine.pooled_metrics([negative])["f1"])
        self.assertIsNone(engine.pooled_metrics([])["f1"])
        missed = engine.match_one_to_one([], [[0, 0, 10, 10]])
        self.assertEqual(engine.pooled_metrics([missed])["f1"], 0.)

    def test_pooled_f1_uses_counts(self):
        value = engine.pooled_metrics([dict(tp=1, fp=0, fn=0, gt_count=1),
                                       dict(tp=0, fp=8, fn=1, gt_count=1)])
        self.assertAlmostEqual(value["f1"], 2 / 11)

    def test_gt_scores_use_absolute_probability_and_subcell_fallback(self):
        probability = np.full((56, 56), .12)
        probability[0, 0], probability[55, 55] = .28, .93
        value = engine.gt_region_scores(probability, [[0, 0, 4, 4], [223.8, 223.8, 224, 224]], 224, 224)
        self.assertAlmostEqual(value[0]["max_score"], .28)
        self.assertFalse(value[0]["subcell_center_fallback"])
        self.assertAlmostEqual(value[1]["max_score"], .93)
        self.assertTrue(value[1]["subcell_center_fallback"])
        self.assertEqual(engine.gt_region_scores(probability, [], 224, 224), [])
        with self.assertRaises(ValueError):
            engine.gt_region_scores(probability, [[0, 0, 0, 4]], 224, 224)

    def test_microbatch_loss_matches_full_batch_with_negative_and_unequal_boxes(self):
        engine.seed_all(52)
        boxes = [[[10, 10, 32, 40], [100, 100, 140, 150]], [], [[40, 30, 90, 100]]]
        full = {name: torch.rand(3, channels, 56, 56, requires_grad=True)
                for name, channels in (("center_logits", 1), ("wh", 2), ("offset", 2),
                                       ("curve_logits", 1), ("tangent", 2))}
        split = {k: v.detach().clone().requires_grad_() for k, v in full.items()}
        complete_loss, _ = engine.supervised_loss(full, {"boxes": boxes}, geometry_weight=0.)
        complete_loss.backward()
        normalizers = engine.loss_normalizers({"boxes": boxes}, geometry_weight=0.)
        accumulated = 0.
        for start, stop in ((0, 2), (2, 3)):
            loss, _ = engine.supervised_loss({k: v[start:stop] for k, v in split.items()},
                {"boxes": boxes[start:stop], "loss_normalizers": normalizers}, geometry_weight=0.)
            accumulated += float(loss.detach())
            loss.backward()
        self.assertAlmostEqual(accumulated, float(complete_loss.detach()), delta=2e-3)
        for key in full:
            torch.testing.assert_close(full[key].grad, split[key].grad, rtol=1e-5, atol=1e-6)


class BindingAndResumeTests(unittest.TestCase):
    def setUp(self):
        self.arm = {"name": "geometry_pretrained", "sha256": engine.SOURCE_SHA["geometry_pretrained"]}
        self.training = {"seed": 2026, "steps": 3, "effective_batch": 4,
                         "microbatch": 2, "learning_rate": 1e-4, "checkpoint_every": 1}
        self.records = [{"id": "reviewed_a"}, {"id": "reviewed_b"}]

    def saved(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        history = [{"step": i, "loss": 1., "sample_ids": [r["id"] for r in
                    engine.batch_records(self.records, 2026, i, 4)]} for i in range(1, 3)]
        return engine.checkpoint_value(model, optimizer, self.arm, self.training, "bound", 2, history, torch.device("cpu"))

    def test_sampler_is_paired_stateless_and_complete_under_replacement(self):
        first = engine.sample_indices(2026, 9, 2, 4)
        torch.rand(80)
        np.random.random(80)
        self.assertEqual(first, engine.sample_indices(2026, 9, 2, 4))
        self.assertEqual(len(first), 4)
        self.assertTrue(all(i in (0, 1) for i in first))
        self.assertEqual(len(set(engine.sample_indices(2026, 1, 8, 4))), 4)

    def test_resume_rejects_missing_rng_optimizer_history_and_changed_binding(self):
        saved = self.saved()
        self.assertEqual(engine.validate_resume(saved, self.arm, self.training, "bound", self.records, "cpu"), 2)
        for key in ("rng", "optimizer", "history"):
            broken = copy.deepcopy(saved)
            del broken[key]
            with self.assertRaises(RuntimeError):
                engine.validate_resume(broken, self.arm, self.training, "bound", self.records, "cpu")
        with self.assertRaises(RuntimeError):
            engine.validate_resume(saved, self.arm, self.training, "new-binding", self.records, "cpu")
        broken = copy.deepcopy(saved)
        broken["history"][1]["step"] = 1
        with self.assertRaises(RuntimeError):
            engine.validate_resume(broken, self.arm, self.training, "bound", self.records, "cpu")

    def test_optimizer_and_rng_resume_reproduce_next_update(self):
        engine.seed_all(2026)
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        def update(net, opt):
            x = torch.rand(4, 2)
            opt.zero_grad()
            net(x).square().sum().backward()
            opt.step()
        update(model, optimizer)
        checkpoint = copy.deepcopy({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                    "rng": engine.rng_state()})
        update(model, optimizer)
        expected = engine.model_state_hash(model)
        restored = torch.nn.Linear(2, 1)
        restored.load_state_dict(checkpoint["model"], strict=True)
        resumed_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
        resumed_optimizer.load_state_dict(checkpoint["optimizer"])
        engine.restore_rng(checkpoint["rng"])
        update(restored, resumed_optimizer)
        self.assertEqual(engine.model_state_hash(restored), expected)

    def test_binding_changes_fail_and_never_overwrite(self):
        with scratch() as temp:
            directory = Path(temp)
            first = engine.bind_or_verify(directory, {"annotations_sha": "first"})
            self.assertEqual(first, engine.bind_or_verify(directory, {"annotations_sha": "first"}))
            with self.assertRaises(RuntimeError):
                engine.bind_or_verify(directory, {"annotations_sha": "changed"})
            self.assertEqual(first, engine.sha256(directory / "run_binding.json"))

    def test_checkpoint_index_detects_orphaned_and_changed_checkpoint(self):
        with scratch() as temp:
            directory = Path(temp)
            saved = self.saved()
            index = {"checkpoints": []}
            engine.save_checkpoint_once(directory, saved, index)
            self.assertEqual(len(engine.verify_checkpoint_index(directory)["checkpoints"]), 1)
            with (directory / "step_000002.pt").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaises(RuntimeError):
                engine.verify_checkpoint_index(directory)
        with scratch() as temp:
            directory = Path(temp)
            (directory / "step_000001.pt").write_bytes(b"uncommitted")
            with self.assertRaises(RuntimeError):
                engine.verify_checkpoint_index(directory)

    def test_test_inference_requires_both_final_locks(self):
        with scratch() as temp:
            directory = Path(temp)
            engine.atomic_json(directory / "final_lock.json", {"payload": {"binding_sha256": "bound", "finals": []}})
            with self.assertRaises(RuntimeError):
                engine.verify_final_lock(directory, "bound")


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
