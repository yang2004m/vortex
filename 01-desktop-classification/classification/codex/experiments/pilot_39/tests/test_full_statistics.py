import unittest

import _bootstrap

from pilot_39_full_worker import (
    MAP_ORDER,
    PAIR_ORDER,
    build_statistics,
    validate_full_statistics,
)


def prediction(component_id, box=None, area=100):
    return {
        "component_id": component_id,
        "box": list(box or [10, 10, 20, 20]),
        "component_area_pixels": area,
    }


def match(component_id, gt_index, pred_box=None, gt_box=None, iou=0.75):
    return {
        "component_id": component_id,
        "pred_rank": component_id - 1,
        "pred_original_index": component_id - 1,
        "pred_box": list(pred_box or [10, 10, 20, 20]),
        "gt_index": gt_index,
        "gt_box": list(gt_box or [10, 10, 20, 20]),
        "iou": iou,
    }


def map_payload(predictions=None, matches=None, constant=False):
    return {
        "predictions": list(predictions or []),
        "matches": list(matches or []),
        "normalization": {"constant": constant},
    }


def image_result(index, gt_count=1, map_overrides=None, semantic="vortex"):
    gt_boxes = []
    for gt_index in range(gt_count):
        x1 = 10 + gt_index * 30
        gt_boxes.append([x1, 10, x1 + 10, 20])
    maps = {name: map_payload() for name in MAP_ORDER}
    if map_overrides:
        maps.update(map_overrides)
    return {
        "image_index": index,
        "filename": "image_{:02d}.jpg".format(index),
        "gt_boxes": gt_boxes,
        "pred_cls": 1 if semantic == "vortex" else 0,
        "pred_class_name": "1" if semantic == "vortex" else "0",
        "pred_semantic": semantic,
        "logits": [-1.0, 1.0] if semantic == "vortex" else [1.0, -1.0],
        "maps": maps,
    }


class FullStatisticsTests(unittest.TestCase):
    def test_fp_area_cumulative_bins_and_box_flags(self):
        areas = [1, 10, 11, 50, 51, 100, 101, 500, 501, 1000, 1001, 5001]
        predictions = []
        for component_id, area in enumerate(areas, 1):
            box = [5, 5, 6, 6]
            if area == 5001:
                box = [0, 0, 440, 440]
            elif area == 10:
                box = [0, 5, 1, 6]
            predictions.append(prediction(component_id, box=box, area=area))
        matched_small = prediction(99, box=[20, 20, 21, 21], area=1)
        predictions.append(matched_small)
        overrides = {
            "M0_SAF_only": map_payload(
                predictions,
                [match(99, 0, pred_box=matched_small["box"])],
            )
        }
        stats = build_statistics([image_result(1, map_overrides=overrides)])
        row = stats["long_rows"][0]
        self.assertEqual(row["fp"], 12)
        self.assertEqual(row["fp_area_le_10"], 2)
        self.assertEqual(row["fp_area_le_50"], 4)
        self.assertEqual(row["fp_area_le_100"], 6)
        self.assertEqual(row["fp_area_le_500"], 8)
        self.assertEqual(row["fp_area_le_1000"], 10)
        self.assertEqual(row["fp_area_gt_5000"], 1)
        self.assertEqual(row["full_frame_box_count"], 1)
        self.assertEqual(row["border_touch_box_count"], 2)

    def test_all_four_m2_m3_transitions_are_explicit_and_ordered(self):
        predictions_m2 = [prediction(1), prediction(2, box=[40, 10, 50, 20])]
        predictions_m3 = [prediction(3), prediction(4, box=[70, 10, 80, 20])]
        image = image_result(
            1,
            gt_count=4,
            map_overrides={
                "M2_PSA_only": map_payload(
                    predictions_m2,
                    [match(1, 0), match(2, 1, pred_box=[40, 10, 50, 20], gt_box=[40, 10, 50, 20])],
                ),
                "M3_PSA_x_SAF": map_payload(
                    predictions_m3,
                    [match(3, 0), match(4, 2, pred_box=[70, 10, 80, 20], gt_box=[70, 10, 80, 20])],
                ),
            },
        )
        stats = build_statistics([image])
        self.assertEqual(
            [row["transition"] for row in stats["transition_rows"]],
            ["hit_to_hit", "hit_to_miss", "miss_to_hit", "miss_to_miss"],
        )
        self.assertEqual(stats["transition_counts"]["hit_to_miss"], 1)
        self.assertEqual(stats["transition_counts"]["miss_to_hit"], 1)

    def test_pairwise_order_delta_and_classification_deduplication(self):
        overrides = {
            "M0_SAF_only": map_payload([prediction(1)], []),
            "M1_SA_x_SAF": map_payload([prediction(2), prediction(3)], [match(2, 0)]),
        }
        stats = build_statistics([image_result(1, map_overrides=overrides)])
        self.assertEqual(len(stats["pairwise_rows"]), 6)
        self.assertEqual(
            [(row["map_a"], row["map_b"]) for row in stats["pairwise_rows"]],
            list(PAIR_ORDER),
        )
        first = stats["pairwise_rows"][0]
        self.assertEqual(first["delta_prediction_count_b_minus_a"], 1)
        self.assertEqual(first["delta_tp_b_minus_a"], 1)
        self.assertEqual(stats["classification_summary"]["vortex_count"], 1)
        with self.assertRaises(RuntimeError):
            build_statistics([image_result(1, semantic="unverified")])

    def test_micro_metrics_and_single_multi_groups(self):
        single = image_result(
            1,
            gt_count=1,
            map_overrides={
                "M0_SAF_only": map_payload(
                    [prediction(1), prediction(2)], [match(1, 0)]
                )
            },
        )
        multi = image_result(2, gt_count=2)
        stats = build_statistics([single, multi])
        summary = stats["summary_rows"][0]
        self.assertEqual((summary["tp"], summary["fp"], summary["fn"]), (1, 1, 2))
        self.assertAlmostEqual(summary["precision"], 0.5)
        self.assertAlmostEqual(summary["recall"], 1.0 / 3.0)
        groups = {
            row["gt_group"]: row
            for row in stats["group_rows"]
            if row["map"] == "M0_SAF_only"
        }
        self.assertEqual(groups["single"]["image_count"], 1)
        self.assertEqual(groups["multi"]["gt_count"], 2)
        self.assertEqual(groups["multi"]["precision"], 0.0)

    def test_full_cardinality_156_39_45_234_and_validation(self):
        images = []
        for index in range(1, 40):
            gt_count = 1
            if 35 <= index <= 38:
                gt_count = 2
            elif index == 39:
                gt_count = 3
            images.append(image_result(index, gt_count=gt_count))
        stats = build_statistics(images)
        self.assertTrue(validate_full_statistics(images, stats, 39, 45))
        self.assertEqual(len(stats["long_rows"]), 156)
        self.assertEqual(len(stats["wide_rows"]), 39)
        self.assertEqual(len(stats["transition_rows"]), 45)
        self.assertEqual(len(stats["pairwise_rows"]), 234)
        broken = dict(stats)
        broken["pairwise_rows"] = stats["pairwise_rows"][:-1]
        with self.assertRaises(RuntimeError):
            validate_full_statistics(images, broken, 39, 45)


if __name__ == "__main__":
    unittest.main()
