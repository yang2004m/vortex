"""Equivalent fixtures for the explicitly authorized historical39 CV contract.

These tests never train a detector and never modify original data or results.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import copy
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch

import legacy39_cv as cv


def fixture(root):
    authorization = {"authorized": True, "scope": cv.SCOPE,
                     "human_user_instruction": "Reuse the existing 39 images and 45 boxes for date-grouped CV.",
                     "originals_modified": False}
    rows = []
    for i in range(39):
        date, frame = f"200301{i // 3 + 1:02d}", i % 3
        path = root / f"N{date}G{frame:06d}.png"
        Image.new("RGB", (32, 32), (i + 1, 2 * i, 3 * i)).save(path)
        boxes = [[1., 1., 10., 10.]] + ([[16., 16., 30., 30.]] if i < 6 else [])
        rows.append({"id": f"fixture_{i:02d}", "path": str(path), "sha256": cv.sha256(path),
                     "width": 32, "height": 32, "date": date, "group_id": "DATE_" + date,
                     "fold": (i // 3) % 3, "boxes": boxes, "annotation_source": cv.ANNOTATION_SOURCE})
    return {"schema_version": 1, "records": rows}, authorization


def oof_rows(originals, seed=26, arm="box_pretrained"):
    return [{"id": r["id"], "cv_seed": seed, "arm": arm, "held_out_fold": r["fold"],
             "group_id": r["group_id"], "image_sha256": r["sha256"],
             "ground_truth_boxes_native": copy.deepcopy(r["boxes"]), "annotation_source": cv.ANNOTATION_SOURCE,
             "tp": len(r["boxes"]), "fp": 0, "fn": 0, "gt_count": len(r["boxes"]),
             "new_human_review": False, "historically_seen_by_workflow": True} for r in originals]


class CVContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="bridge_cv_test_", dir=cv.ROOT)
        self.root = Path(self.temp.name)
        self.manifest, self.authorization = fixture(self.root)
        self.rows = self.manifest["records"]

    def tearDown(self):
        if not self.root.resolve().is_relative_to(cv.ROOT.resolve()):
            raise RuntimeError("Fixture cleanup must remain inside the project")
        self.temp.cleanup()

    def validate(self, manifest=None, authorization=None, **kwargs):
        return cv.validate_records(manifest or self.manifest, authorization or self.authorization, **kwargs)

    def test_exact_39_45_and_original_provenance(self):
        rows = self.validate(historical_records=self.rows)
        self.assertEqual(len(rows), 39)
        self.assertEqual(sum(len(r["boxes"]) for r in rows), 45)
        self.assertTrue(all(r["annotation_source"] == cv.ANNOTATION_SOURCE for r in rows))
        self.assertTrue(all("human_confirmation" not in r and "reviewed_by" not in r for r in rows))
        broken = copy.deepcopy(self.manifest)
        broken["records"][0]["boxes"].pop()
        with self.assertRaisesRegex(ValueError, "39 images and 45 boxes"):
            self.validate(broken)

    def test_missing_or_wrong_authorization_fails_closed(self):
        for values in ({"authorized": False}, {"scope": "new_expert_validation"},
                       {"human_user_instruction": ""}, {"originals_modified": True}):
            with self.subTest(values=values):
                authorization = {**self.authorization, **values}
                with self.assertRaises(RuntimeError):
                    self.validate(authorization=REDACTED_VALUE)

    def test_provided_annotation_cannot_become_new_human_review(self):
        for key, value in (("human_confirmation", True), ("reviewed_by", "AI operator"), ("status", "complete"),
                           ("annotation_source", "new expert review")):
            with self.subTest(key=key):
                manifest = copy.deepcopy(self.manifest)
                manifest["records"][0][key] = value
                with self.assertRaises(ValueError):
                    self.validate(manifest)

    def test_date_groups_remain_wholly_held_out(self):
        records = self.validate()
        tested = []
        for fold in range(3):
            data = cv.fold_dataset(records, fold)
            self.assertFalse(data["dev"])
            self.assertFalse({r["id"] for r in data["train"]} & {r["id"] for r in data["test"]})
            self.assertFalse({r["group_id"] for r in data["train"]} & {r["group_id"] for r in data["test"]})
            tested.extend(r["id"] for r in data["test"])
        self.assertCountEqual(tested, [r["id"] for r in records])
        manifest = copy.deepcopy(self.manifest)
        manifest["records"][0]["fold"] = 1
        with self.assertRaisesRegex(ValueError, "entire date group"):
            self.validate(manifest)

    def test_duplicate_ids_paths_and_hashes_rejected(self):
        for key in ("id", "path", "sha256"):
            with self.subTest(key=key):
                manifest = copy.deepcopy(self.manifest)
                manifest["records"][1][key] = manifest["records"][0][key]
                with self.assertRaises(ValueError):
                    self.validate(manifest, verify_files=False)

    def test_changed_image_hash_or_dimensions_rejected(self):
        image = Path(self.rows[0]["path"])
        image.write_bytes(image.read_bytes() + b"changed")
        with self.assertRaisesRegex(RuntimeError, "image changed"):
            self.validate()
        manifest = copy.deepcopy(self.manifest)
        manifest["records"][0]["sha256"] = cv.sha256(image)
        manifest["records"][0]["width"] = 33
        with self.assertRaisesRegex(RuntimeError, "dimensions changed"):
            self.validate(manifest)

    def test_history_hash_set_and_boxes_must_match_source_bound_originals(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["records"][0]["boxes"][0][0] += .1
        with self.assertRaisesRegex(RuntimeError, "remain unchanged"):
            self.validate(manifest, historical_records=self.rows)
        historical = copy.deepcopy(self.rows)
        historical[0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "historical positive image set"):
            self.validate(historical_records=historical)

    def test_oof_exactly_once_and_pooled_counts(self):
        rows = oof_rows(self.rows)
        metrics = cv.validate_oof_records(rows, self.rows, 26, "box_pretrained")
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"], metrics["f1"]), (45, 0, 0, 1.))
        duplicate = copy.deepcopy(rows)
        duplicate[-1] = copy.deepcopy(duplicate[0])
        with self.assertRaisesRegex(RuntimeError, "exactly once"):
            cv.validate_oof_records(duplicate, self.rows, 26, "box_pretrained")
        wrong_fold = copy.deepcopy(rows)
        wrong_fold[0]["held_out_fold"] = 1
        with self.assertRaisesRegex(RuntimeError, "held-out fold"):
            cv.validate_oof_records(wrong_fold, self.rows, 26, "box_pretrained")
        rows[0].update(tp=0, fn=rows[0]["gt_count"], fp=3)
        metrics = cv.validate_oof_records(rows, self.rows, 26, "box_pretrained")
        self.assertEqual(metrics["f1"], 86 / 91)

    def test_oof_cannot_omit_historical_disclosure(self):
        rows = oof_rows(self.rows)
        rows[0]["new_human_review"] = True
        with self.assertRaisesRegex(RuntimeError, "historical provenance"):
            cv.validate_oof_records(rows, self.rows, 26, "box_pretrained")

    def test_receipt_requires_current_hashes_and_full_coverage(self):
        code = self.root / "example.py"
        code.write_text("original", encoding="utf-8")
        review = self.root / "review"
        review.mkdir()
        receipt = review / "cv_acceptance.json"
        receipt.write_text(json.dumps({"status": "PASS", "files": [{"path": str(code), "sha256": cv.sha256(code)}]}), encoding="utf-8")
        self.assertTrue(cv.verify_receipt(receipt, {code})["passed"])
        self.assertFalse(cv.verify_receipt(receipt, {code, self.root / "missing.py"})["passed"])
        code.write_text("changed", encoding="utf-8")
        self.assertFalse(cv.verify_receipt(receipt, {code})["passed"])

    def test_binding_can_resume_identically_but_cannot_be_rebound(self):
        run = self.root / "run"
        run.mkdir()
        payload = {"folds": 3, "image_sha256": self.rows[0]["sha256"]}
        signature = cv.bind_cv(run, payload)
        self.assertEqual(cv.bind_cv(run, payload), signature)
        with self.assertRaisesRegex(RuntimeError, "cannot be overwritten"):
            cv.bind_cv(run, {**payload, "folds": 2})

    def test_same_actual_batch_order_for_both_arms(self):
        dataset = cv.fold_dataset(self.rows, 0)
        protocol = {"training": {"seed": 26, "steps": 600, "effective_batch": 4}}
        order = cv.batch_order(dataset["train"], protocol)
        self.assertEqual(len(order), 600)
        self.assertEqual(order, cv.batch_order(dataset["train"], protocol))
        test_ids = {r["id"] for r in dataset["test"]}
        self.assertTrue(all(not (set(row["sample_ids"]) & test_ids) for row in order))

    def test_cv_protocol_freezes_budget_seeds_and_training(self):
        original = {"training": {"encoder_frozen": True, "new_real_curve_loss": False,
                                 "effective_batch": 4, "microbatch": 2},
                    "arms": [{"name": "box_pretrained"}, {"name": "geometry_pretrained"}]}
        protocol = {"schema_version": 1, "folds": 3, "seeds": [26, 42, 2026], "max_optimizer_updates": 10800,
                    "training": {"steps": 600, "checkpoint_every": 300}, "base_protocol": original,
                    "manifest_path": "data/legacy39.json", "authorization_path": "review/legacy39_authorization.json"}
        with patch.object(cv.engine, "validate_protocol"):
            cv.validate_cv_protocol(protocol, original)
            for update in ({"seeds": [26, 42, 2027]}, {"folds": 3.}, {"max_optimizer_updates": 12000},
                           {"training": {"steps": 600., "checkpoint_every": 300}},
                           {"training": {"steps": 601, "checkpoint_every": 300}},
                           {"manifest_path": "data/annotations.json"}):
                with self.subTest(update=update), self.assertRaises((ValueError, RuntimeError)):
                    cv.validate_cv_protocol({**protocol, **update}, original)

    def test_check_branch_does_not_train_write_status_or_lock(self):
        argv = ["legacy39_cv.py", "--check", "--device", "cpu"]
        with patch.object(sys, "argv", argv), patch.object(cv, "inspect_inputs", return_value=({}, {}, [], {"status": "PASS"})), \
                patch.object(cv, "run_cv", side_effect=AssertionError("check attempted training")), \
                patch.object(cv, "ProcessLock", side_effect=AssertionError("check attempted lock write")), \
                patch.object(cv, "atomic_json", side_effect=AssertionError("check attempted output write")), \
                patch("builtins.print"):
            self.assertEqual(cv.main(), 0)

    def test_aggregate_exports_all_234_oof_rows_and_six_pooled_summaries(self):
        run = self.root / "aggregate"
        run.mkdir()
        arms = [{"name": "box_pretrained"}, {"name": "geometry_pretrained"}]
        protocol = {"base_protocol": {"arms": arms}}
        jobs = {}
        for fold in range(3):
            for seed in cv.SEEDS:
                directory = run / f"fold_{fold}" / f"seed_{seed}"
                signature = f"fixture_binding_{fold}_{seed}"
                jobs[(fold, seed)] = {"directory": directory, "binding_sha256": signature}
                originals = cv.fold_dataset(self.rows, fold)["test"]
                for arm in arms:
                    target = directory / "evaluation/test" / arm["name"]
                    target.mkdir(parents=True)
                    for row in oof_rows(originals, seed, arm["name"]):
                        row.update(binding_sha256=signature, final_sha256="f" * 64, center_heatmap="fixture_heatmap.npz",
                                   predictions_native=[dict(zip(("x1", "y1", "x2", "y2"), box), score=1.)
                                                       for box in row["ground_truth_boxes_native"]])
                        key = hashlib.sha256(row["id"].encode()).hexdigest()[:20]
                        (target / (key + ".json")).write_text(json.dumps(row), encoding="utf-8")
        summary = cv.aggregate(run, protocol, self.rows, jobs, "parent_fixture")
        self.assertEqual(len(summary["seed_metrics"]), 6)
        self.assertEqual(len(summary["per_fold"]), 18)
        self.assertTrue(all((r["images"], r["tp"], r["gt_count"], r["f1"]) == (39, 45, 45, 1.)
                            for r in summary["seed_metrics"]))
        with (run / "oof_source.csv").open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 234)
        self.assertEqual(summary["three_seed_mean_and_sample_sd"]["box_pretrained"]["f1"],
                         {"mean": 1., "sample_sd": 0.})


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
