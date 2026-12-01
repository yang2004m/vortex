# 原始来源：D:\Study\classification\codex\experiments\pilot_39\code\localization_protocol.py
# 对应实验：定位统计。
# 直接复制原有多框定位统计代码，保留原有注释；本次未运行。

"""Fixed localization protocol for the three-image PILOT-39 smoke run."""

from __future__ import print_function

from functools import lru_cache
from fractions import Fraction
from pathlib import Path

from runtime_bootstrap import bootstrap_windows_conda_dlls

bootstrap_windows_conda_dlls()

import cv2
import numpy as np


def parse_box_file(path):
    records = []
    seen = set()
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            fields = stripped.split()
            filename = fields[0]
            if filename in seen:
                raise ValueError("Duplicate filename at line {}: {}".format(line_number, filename))
            coordinates = fields[1:]
            if not coordinates or len(coordinates) % 4 != 0:
                raise ValueError(
                    "Line {} must contain one or more complete boxes".format(line_number)
                )
            boxes = []
            for offset in range(0, len(coordinates), 4):
                box = [float(value) for value in coordinates[offset : offset + 4]]
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError("Invalid box at line {}: {}".format(line_number, box))
                boxes.append(box)
            records.append(
                {
                    "filename": filename,
                    "line_number": line_number,
                    "boxes": boxes,
                }
            )
            seen.add(filename)
    return records


def select_gt_records(records, filenames):
    lookup = {record["filename"]: record for record in records}
    selected = []
    for filename in filenames:
        if filename not in lookup:
            raise KeyError("No GT annotation for {}".format(filename))
        selected.append(lookup[filename])
    return selected


def minmax_normalize(array):
    value = np.asarray(array, dtype=np.float32)
    if value.ndim != 2:
        raise ValueError("Expected a 2-D map, got {}".format(value.shape))
    if not np.isfinite(value).all():
        raise ValueError("Map contains NaN or Inf")
    minimum = float(value.min())
    maximum = float(value.max())
    if maximum <= minimum:
        return np.zeros_like(value, dtype=np.float32), {
            "input_min": minimum,
            "input_max": maximum,
            "constant": True,
        }
    normalized = (value - minimum) / (maximum - minimum)
    return normalized.astype(np.float32, copy=False), {
        "input_min": minimum,
        "input_max": maximum,
        "constant": False,
    }


def connected_component_boxes(normalized_map, threshold=0.2):
    value = np.asarray(normalized_map, dtype=np.float32)
    if value.ndim != 2:
        raise ValueError("Expected a 2-D normalized map")
    if not np.isfinite(value).all():
        raise ValueError("Normalized map contains NaN or Inf")
    binary = (value >= float(threshold)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8, ltype=cv2.CV_32S
    )
    predictions = []
    for component_id in range(1, count):
        x = int(stats[component_id, cv2.CC_STAT_LEFT])
        y = int(stats[component_id, cv2.CC_STAT_TOP])
        width = int(stats[component_id, cv2.CC_STAT_WIDTH])
        height = int(stats[component_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area < 1:
            continue
        predictions.append(
            {
                "component_id": component_id,
                "component_area_pixels": area,
                "box": [float(x), float(y), float(x + width), float(y + height)],
            }
        )
    predictions.sort(key=lambda item: tuple(item["box"]) + (item["component_id"],))
    return binary, predictions, labels


def _fraction(value):
    if isinstance(value, Fraction):
        return value
    return Fraction(str(value))


def iou_fraction(box_a, box_b):
    ax1, ay1, ax2, ay2 = [_fraction(value) for value in box_a]
    bx1, by1, bx2, by2 = [_fraction(value) for value in box_b]
    intersection_width = max(Fraction(0), min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(Fraction(0), min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    area_a = max(Fraction(0), ax2 - ax1) * max(Fraction(0), ay2 - ay1)
    area_b = max(Fraction(0), bx2 - bx1) * max(Fraction(0), by2 - by1)
    union = area_a + area_b - intersection
    return Fraction(0) if union <= 0 else intersection / union


def box_iou(box_a, box_b):
    return float(iou_fraction(box_a, box_b))


def deterministic_match(predictions, gt_boxes, iou_threshold=0.5):
    """Find the exact lexicographic optimum requested by the smoke protocol.

    Objective order: maximum match count, maximum total IoU, then the
    lexicographically smallest explicit key based on prediction coordinates,
    stable component ID, and original GT order.
    """
    threshold = _fraction(iou_threshold)
    normalized_predictions = []
    component_ids = set()
    for original_index, prediction in enumerate(predictions):
        if "box" not in prediction or "component_id" not in prediction:
            raise ValueError("Each prediction requires box and component_id")
        component_id = int(prediction["component_id"])
        if component_id in component_ids:
            raise ValueError("component_id must be unique")
        component_ids.add(component_id)
        box = [float(value) for value in prediction["box"]]
        normalized_predictions.append(
            {
                "original_index": original_index,
                "component_id": component_id,
                "box": box,
            }
        )
    normalized_predictions.sort(
        key=lambda item: tuple(item["box"]) + (item["component_id"],)
    )

    allowed = []
    for gt_index, gt_box in enumerate(gt_boxes):
        edges = []
        for pred_rank, prediction in enumerate(normalized_predictions):
            value = iou_fraction(prediction["box"], gt_box)
            if value > threshold:
                edges.append((pred_rank, value))
        allowed.append(tuple(edges))

    def tie_key(matches):
        values = []
        for pred_rank, gt_index, _ in matches:
            prediction = normalized_predictions[pred_rank]
            values.append(
                tuple(_fraction(value) for value in prediction["box"])
                + (gt_index, prediction["component_id"])
            )
        return tuple(sorted(values))

    def is_better(candidate, incumbent):
        if incumbent is None:
            return True
        candidate_count = len(candidate)
        incumbent_count = len(incumbent)
        if candidate_count != incumbent_count:
            return candidate_count > incumbent_count
        candidate_total = sum((item[2] for item in candidate), Fraction(0))
        incumbent_total = sum((item[2] for item in incumbent), Fraction(0))
        if candidate_total != incumbent_total:
            return candidate_total > incumbent_total
        candidate_key = tie_key(candidate)
        incumbent_key = tie_key(incumbent)
        if candidate_key != incumbent_key:
            return candidate_key < incumbent_key
        return tuple(candidate) < tuple(incumbent)

    @lru_cache(maxsize=None)
    def solve(gt_index, used_mask):
        if gt_index == len(gt_boxes):
            return tuple()
        best = solve(gt_index + 1, used_mask)
        for pred_rank, value in allowed[gt_index]:
            bit = 1 << pred_rank
            if used_mask & bit:
                continue
            suffix = solve(gt_index + 1, used_mask | bit)
            candidate = ((pred_rank, gt_index, value),) + suffix
            if is_better(candidate, best):
                best = candidate
        return best

    chosen = solve(0, 0)
    matches = []
    for pred_rank, gt_index, value in sorted(chosen, key=lambda item: item[1]):
        prediction = normalized_predictions[pred_rank]
        matches.append(
            {
                "pred_rank": pred_rank,
                "pred_original_index": prediction["original_index"],
                "component_id": prediction["component_id"],
                "pred_box": prediction["box"],
                "gt_index": gt_index,
                "gt_box": [float(value) for value in gt_boxes[gt_index]],
                "iou": float(value),
            }
        )
    return matches


def metrics_from_matches(prediction_count, gt_count, matches):
    true_positive = len(matches)
    false_positive = int(prediction_count) - true_positive
    false_negative = int(gt_count) - true_positive
    precision = (
        float(true_positive) / float(true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        float(true_positive) / float(true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

