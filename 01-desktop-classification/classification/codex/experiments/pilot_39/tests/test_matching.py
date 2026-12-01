import unittest

import _bootstrap

from localization_protocol import (
    box_iou,
    deterministic_match,
    metrics_from_matches,
)


def prediction(component_id, box):
    return {"component_id": component_id, "box": list(box)}


class MatchingTests(unittest.TestCase):
    def test_empty_inputs(self):
        self.assertEqual(deterministic_match([], [], 0.5), [])
        self.assertEqual(deterministic_match([], [[0, 0, 1, 1]], 0.5), [])

    def test_iou_exactly_half_is_excluded(self):
        gt = [[0, 0, 10, 10]]
        exactly_half = [prediction(1, [0, 0, 10, 5])]
        above_half = [prediction(1, [0, 0, 10, 6])]
        self.assertEqual(deterministic_match(exactly_half, gt, 0.5), [])
        self.assertEqual(len(deterministic_match(above_half, gt, 0.5)), 1)

    def test_maximum_cardinality_precedes_single_best_iou(self):
        gt = [[0, 0, 10, 10], [5, 0, 15, 10]]
        predictions = [
            prediction(1, [0, 0, 15, 10]),
            prediction(2, [0, 0, 10, 10]),
        ]
        matches = deterministic_match(predictions, gt, 0.5)
        self.assertEqual(len(matches), 2)

    def test_total_iou_breaks_equal_cardinality(self):
        gt = [[0, 0, 10, 10]]
        predictions = [
            prediction(1, [-1, 0, 9, 10]),
            prediction(2, [0, 0, 10, 10]),
        ]
        matches = deterministic_match(predictions, gt, 0.5)
        self.assertEqual(matches[0]["component_id"], 2)
        self.assertEqual(matches[0]["iou"], 1.0)

    def test_coordinate_tie_break_and_input_shuffle(self):
        gt = [[0, 0, 10, 10]]
        left = prediction(7, [-1, 0, 9, 10])
        right = prediction(3, [1, 0, 11, 10])
        first = deterministic_match([right, left], gt, 0.5)
        second = deterministic_match([left, right], gt, 0.5)
        self.assertEqual(first[0]["pred_box"], [-1.0, 0.0, 9.0, 10.0])
        self.assertEqual(first[0]["pred_box"], second[0]["pred_box"])
        self.assertEqual(first[0]["component_id"], second[0]["component_id"])

    def test_gt_order_is_deterministic_under_symmetry(self):
        gt = [[0, 0, 10, 10], [0, 0, 10, 10]]
        predictions = [
            prediction(2, [1, 0, 11, 10]),
            prediction(1, [-1, 0, 9, 10]),
        ]
        matches = deterministic_match(predictions, gt, 0.5)
        by_gt = {item["gt_index"]: item for item in matches}
        self.assertEqual(by_gt[0]["component_id"], 1)
        self.assertEqual(by_gt[1]["component_id"], 2)

    def test_duplicate_coordinates_use_component_id(self):
        gt = [[0, 0, 10, 10]]
        predictions = [
            prediction(9, [0, 0, 10, 10]),
            prediction(4, [0, 0, 10, 10]),
        ]
        matches = deterministic_match(predictions, gt, 0.5)
        self.assertEqual(matches[0]["component_id"], 4)

    def test_tp_fp_fn_and_f1(self):
        metrics = metrics_from_matches(3, 2, [object()])
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (1, 2, 1))
        self.assertAlmostEqual(metrics["precision"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.4)

    def test_touching_boxes_have_zero_iou_without_plus_one(self):
        self.assertEqual(box_iou([0, 0, 10, 10], [10, 0, 20, 10]), 0.0)


if __name__ == "__main__":
    unittest.main()

