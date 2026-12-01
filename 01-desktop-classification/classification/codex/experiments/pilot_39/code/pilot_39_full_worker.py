"""Worker for PILOT-39-FULL using the frozen smoke-tested map pipeline."""

from __future__ import print_function

import argparse
import csv
import itertools
import json
import os
import platform
import random
import sys
import time
import traceback
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from runtime_bootstrap import bootstrap_windows_conda_dlls

DLL_BOOTSTRAP = bootstrap_windows_conda_dlls()

import cv2
import numpy as np
import PIL
from PIL import Image
import torch

from extract_four_maps import extract_four_maps_single_forward, tensor_to_numpy_2d
from integrity import (
    IntegrityError,
    ensure_within,
    git_state,
    safe_output_path,
    validate_git_state,
    write_json,
)
from localization_protocol import (
    connected_component_boxes,
    deterministic_match,
    minmax_normalize,
    parse_box_file,
)
from smoke_worker import (
    MAP_ORDER,
    draw_overlay,
    load_model,
    preprocess_image,
    select_device,
)


MAP_PREFIX = {
    "M0_SAF_only": "M0",
    "M1_SA_x_SAF": "M1",
    "M2_PSA_only": "M2",
    "M3_PSA_x_SAF": "M3",
}
PAIR_ORDER = list(itertools.combinations(MAP_ORDER, 2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    return parser.parse_args()


def metric_values(tp, fp, fn):
    tp = int(tp)
    fp = int(fp)
    fn = int(fn)
    precision = float(tp) / float(tp + fp) if tp + fp else 0.0
    recall = float(tp) / float(tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _validate_box(box):
    if len(box) != 4:
        raise RuntimeError("Prediction box must have four coordinates")
    values = [float(value) for value in box]
    if not all(value.is_integer() for value in values):
        raise RuntimeError("Connected-component box coordinates must be integer-derived")
    x1, y1, x2, y2 = values
    if not (0.0 <= x1 < x2 <= 440.0 and 0.0 <= y1 < y2 <= 440.0):
        raise RuntimeError("Prediction box is outside 440x440: {}".format(values))
    return values


def build_statistics(image_results):
    """Derive every table from one in-memory source of truth."""
    long_rows = []
    wide_rows = []
    flat_predictions = []
    matching_details = []
    per_image_map_rows = {}

    filenames = [item["filename"] for item in image_results]
    if len(filenames) != len(set(filenames)):
        raise RuntimeError("Duplicate image result filename")

    for image in image_results:
        image_index = int(image["image_index"])
        filename = image["filename"]
        gt_boxes = image["gt_boxes"]
        gt_count = len(gt_boxes)
        gt_group = "single" if gt_count == 1 else "multi"
        if set(image["maps"]) != set(MAP_ORDER):
            raise RuntimeError("Each image must contain exactly M0/M1/M2/M3")

        wide = {
            "image_index": image_index,
            "filename": filename,
            "pred_cls": int(image["pred_cls"]),
            "pred_class_name": image["pred_class_name"],
            "pred_semantic": image["pred_semantic"],
            "logits": compact_json(image["logits"]),
            "gt_group": gt_group,
            "gt_count": gt_count,
        }

        for map_name in MAP_ORDER:
            payload = image["maps"][map_name]
            predictions = payload["predictions"]
            matches = payload["matches"]
            pred_by_id = {}
            for prediction in predictions:
                component_id = int(prediction["component_id"])
                if component_id in pred_by_id:
                    raise RuntimeError("Duplicate component_id within an image/map")
                box = _validate_box(prediction["box"])
                area = int(prediction["component_area_pixels"])
                if area < 1:
                    raise RuntimeError("Component area must be >=1")
                pred_by_id[component_id] = {
                    "component_id": component_id,
                    "box": box,
                    "component_area_pixels": area,
                }

            match_by_component = {}
            match_by_gt = {}
            for match in matches:
                component_id = int(match["component_id"])
                gt_index = int(match["gt_index"])
                if component_id not in pred_by_id:
                    raise RuntimeError("Matched component does not exist")
                if component_id in match_by_component or gt_index in match_by_gt:
                    raise RuntimeError("Matching is not one-to-one")
                if not 0 <= gt_index < gt_count:
                    raise RuntimeError("Matched GT index is invalid")
                match_by_component[component_id] = match
                match_by_gt[gt_index] = match

            prediction_count = len(predictions)
            tp = len(matches)
            fp = prediction_count - tp
            fn = gt_count - tp
            metrics = metric_values(tp, fp, fn)
            fp_areas = []
            full_frame_count = 0
            border_touch_count = 0

            for prediction in predictions:
                component_id = int(prediction["component_id"])
                box = [float(value) for value in prediction["box"]]
                matched = component_id in match_by_component
                full_frame = box == [0.0, 0.0, 440.0, 440.0]
                touches_border = (
                    box[0] == 0.0
                    or box[1] == 0.0
                    or box[2] == 440.0
                    or box[3] == 440.0
                )
                full_frame_count += int(full_frame)
                border_touch_count += int(touches_border)
                if not matched:
                    fp_areas.append(int(prediction["component_area_pixels"]))
                match = match_by_component.get(component_id)
                flat_predictions.append(
                    {
                        "image_index": image_index,
                        "filename": filename,
                        "map": map_name,
                        "component_id": component_id,
                        "box": box,
                        "component_area_pixels": int(prediction["component_area_pixels"]),
                        "matched": matched,
                        "matched_gt_index": int(match["gt_index"]) if match else None,
                        "iou": float(match["iou"]) if match else None,
                        "full_frame": full_frame,
                        "touches_border": touches_border,
                    }
                )

            matched_gt_indices = sorted(match_by_gt)
            row = {
                "image_index": image_index,
                "filename": filename,
                "map": map_name,
                "pred_cls": int(image["pred_cls"]),
                "pred_class_name": image["pred_class_name"],
                "pred_semantic": image["pred_semantic"],
                "gt_group": gt_group,
                "gt_count": gt_count,
                "prediction_count": prediction_count,
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "zero_prediction": prediction_count == 0,
                "zero_tp": tp == 0,
                "constant_map": bool(payload["normalization"]["constant"]),
                "full_frame_box_count": full_frame_count,
                "border_touch_box_count": border_touch_count,
                "fp_area_le_10": sum(area <= 10 for area in fp_areas),
                "fp_area_le_50": sum(area <= 50 for area in fp_areas),
                "fp_area_le_100": sum(area <= 100 for area in fp_areas),
                "fp_area_le_500": sum(area <= 500 for area in fp_areas),
                "fp_area_le_1000": sum(area <= 1000 for area in fp_areas),
                "fp_area_gt_5000": sum(area > 5000 for area in fp_areas),
                "matched_gt_indices": compact_json(matched_gt_indices),
            }
            long_rows.append(row)
            per_image_map_rows[(filename, map_name)] = row
            prefix = MAP_PREFIX[map_name]
            for key in (
                "prediction_count",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
                "zero_prediction",
                "zero_tp",
                "constant_map",
                "full_frame_box_count",
                "border_touch_box_count",
                "fp_area_le_10",
                "fp_area_le_50",
                "fp_area_le_100",
                "fp_area_le_500",
                "fp_area_le_1000",
                "fp_area_gt_5000",
                "matched_gt_indices",
            ):
                wide["{}_{}".format(prefix, key)] = row[key]

            matching_details.append(
                {
                    "image_index": image_index,
                    "filename": filename,
                    "map": map_name,
                    "gt_boxes_original_order": gt_boxes,
                    "matches": matches,
                    "unmatched_component_ids": sorted(
                        set(pred_by_id) - set(match_by_component)
                    ),
                    "unmatched_gt_indices": sorted(
                        set(range(gt_count)) - set(match_by_gt)
                    ),
                }
            )
        wide_rows.append(wide)

    summary_rows = []
    diagnostic_rows = []
    for map_name in MAP_ORDER:
        selected = [row for row in long_rows if row["map"] == map_name]
        tp = sum(row["tp"] for row in selected)
        fp = sum(row["fp"] for row in selected)
        fn = sum(row["fn"] for row in selected)
        metrics = metric_values(tp, fp, fn)
        summary_rows.append(
            {
                "map": map_name,
                "image_count": len(selected),
                "gt_count": sum(row["gt_count"] for row in selected),
                "prediction_count": sum(row["prediction_count"] for row in selected),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            }
        )
        diagnostic_rows.append(
            {
                "map": map_name,
                "zero_prediction_image_count": sum(bool(row["zero_prediction"]) for row in selected),
                "zero_tp_image_count": sum(bool(row["zero_tp"]) for row in selected),
                "full_frame_box_count": sum(row["full_frame_box_count"] for row in selected),
                "border_touch_box_count": sum(row["border_touch_box_count"] for row in selected),
                "fp_area_le_10": sum(row["fp_area_le_10"] for row in selected),
                "fp_area_le_50": sum(row["fp_area_le_50"] for row in selected),
                "fp_area_le_100": sum(row["fp_area_le_100"] for row in selected),
                "fp_area_le_500": sum(row["fp_area_le_500"] for row in selected),
                "fp_area_le_1000": sum(row["fp_area_le_1000"] for row in selected),
                "fp_area_gt_5000": sum(row["fp_area_gt_5000"] for row in selected),
            }
        )

    group_rows = []
    for map_name in MAP_ORDER:
        for group_name in ("single", "multi"):
            selected = [
                row
                for row in long_rows
                if row["map"] == map_name and row["gt_group"] == group_name
            ]
            tp = sum(row["tp"] for row in selected)
            fp = sum(row["fp"] for row in selected)
            fn = sum(row["fn"] for row in selected)
            metrics = metric_values(tp, fp, fn)
            group_rows.append(
                {
                    "map": map_name,
                    "gt_group": group_name,
                    "image_count": len(selected),
                    "gt_count": sum(row["gt_count"] for row in selected),
                    "prediction_count": sum(row["prediction_count"] for row in selected),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "zero_prediction_image_count": sum(bool(row["zero_prediction"]) for row in selected),
                    "zero_tp_image_count": sum(bool(row["zero_tp"]) for row in selected),
                }
            )

    transition_rows = []
    transition_counts = {
        "hit_to_hit": 0,
        "hit_to_miss": 0,
        "miss_to_hit": 0,
        "miss_to_miss": 0,
    }
    for image in image_results:
        m2_matches = {
            int(match["gt_index"]): match
            for match in image["maps"]["M2_PSA_only"]["matches"]
        }
        m3_matches = {
            int(match["gt_index"]): match
            for match in image["maps"]["M3_PSA_x_SAF"]["matches"]
        }
        for gt_index, gt_box in enumerate(image["gt_boxes"]):
            m2_match = m2_matches.get(gt_index)
            m3_match = m3_matches.get(gt_index)
            if m2_match and m3_match:
                transition = "hit_to_hit"
            elif m2_match:
                transition = "hit_to_miss"
            elif m3_match:
                transition = "miss_to_hit"
            else:
                transition = "miss_to_miss"
            transition_counts[transition] += 1
            transition_rows.append(
                {
                    "image_index": int(image["image_index"]),
                    "filename": image["filename"],
                    "gt_index": gt_index,
                    "gt_box": compact_json(gt_box),
                    "m2_hit": bool(m2_match),
                    "m2_component_id": int(m2_match["component_id"]) if m2_match else None,
                    "m2_pred_box": compact_json(m2_match["pred_box"]) if m2_match else None,
                    "m2_iou": float(m2_match["iou"]) if m2_match else None,
                    "m3_hit": bool(m3_match),
                    "m3_component_id": int(m3_match["component_id"]) if m3_match else None,
                    "m3_pred_box": compact_json(m3_match["pred_box"]) if m3_match else None,
                    "m3_iou": float(m3_match["iou"]) if m3_match else None,
                    "transition": transition,
                }
            )

    pairwise_rows = []
    for image in image_results:
        filename = image["filename"]
        for map_a, map_b in PAIR_ORDER:
            row_a = per_image_map_rows[(filename, map_a)]
            row_b = per_image_map_rows[(filename, map_b)]
            matched_a = set(json.loads(row_a["matched_gt_indices"]))
            matched_b = set(json.loads(row_b["matched_gt_indices"]))
            pairwise_rows.append(
                {
                    "image_index": int(image["image_index"]),
                    "filename": filename,
                    "map_a": map_a,
                    "map_b": map_b,
                    "prediction_count_a": row_a["prediction_count"],
                    "prediction_count_b": row_b["prediction_count"],
                    "delta_prediction_count_b_minus_a": row_b["prediction_count"] - row_a["prediction_count"],
                    "tp_a": row_a["tp"],
                    "tp_b": row_b["tp"],
                    "delta_tp_b_minus_a": row_b["tp"] - row_a["tp"],
                    "fp_a": row_a["fp"],
                    "fp_b": row_b["fp"],
                    "delta_fp_b_minus_a": row_b["fp"] - row_a["fp"],
                    "fn_a": row_a["fn"],
                    "fn_b": row_b["fn"],
                    "delta_fn_b_minus_a": row_b["fn"] - row_a["fn"],
                    "precision_a": row_a["precision"],
                    "precision_b": row_b["precision"],
                    "recall_a": row_a["recall"],
                    "recall_b": row_b["recall"],
                    "f1_a": row_a["f1"],
                    "f1_b": row_b["f1"],
                    "matched_gt_indices_a": compact_json(sorted(matched_a)),
                    "matched_gt_indices_b": compact_json(sorted(matched_b)),
                    "lost_gt_indices": compact_json(sorted(matched_a - matched_b)),
                    "gained_gt_indices": compact_json(sorted(matched_b - matched_a)),
                    "unchanged_hit_gt_indices": compact_json(sorted(matched_a & matched_b)),
                }
            )

    class_counts = {"vortex": 0, "non_vortex": 0}
    class_images = {"vortex": [], "non_vortex": []}
    for image in image_results:
        semantic = image["pred_semantic"]
        if semantic not in class_counts:
            raise RuntimeError("Unverified class semantic: {}".format(semantic))
        class_counts[semantic] += 1
        class_images[semantic].append(
            {
                "image_index": int(image["image_index"]),
                "filename": image["filename"],
                "pred_cls": int(image["pred_cls"]),
                "pred_class_name": image["pred_class_name"],
                "logits": image["logits"],
            }
        )
    classification_summary = {
        "image_count": len(image_results),
        "vortex_count": class_counts["vortex"],
        "non_vortex_count": class_counts["non_vortex"],
        "vortex_images": class_images["vortex"],
        "non_vortex_images": class_images["non_vortex"],
    }

    return {
        "long_rows": long_rows,
        "wide_rows": wide_rows,
        "summary_rows": summary_rows,
        "diagnostic_rows": diagnostic_rows,
        "group_rows": group_rows,
        "transition_rows": transition_rows,
        "transition_counts": transition_counts,
        "pairwise_rows": pairwise_rows,
        "classification_summary": classification_summary,
        "flat_predictions": flat_predictions,
        "matching_details": matching_details,
    }


def validate_full_statistics(image_results, statistics, expected_images=39, expected_gt=45):
    if len(image_results) != expected_images:
        raise RuntimeError("Image result count is not {}".format(expected_images))
    if len(statistics["long_rows"]) != expected_images * 4:
        raise RuntimeError("Long metrics row count is invalid")
    if len(statistics["wide_rows"]) != expected_images:
        raise RuntimeError("Wide metrics row count is invalid")
    if len(statistics["matching_details"]) != expected_images * 4:
        raise RuntimeError("Matching detail count is invalid")
    if len(statistics["transition_rows"]) != expected_gt:
        raise RuntimeError("M2/M3 transition row count is invalid")
    if len(statistics["pairwise_rows"]) != expected_images * 6:
        raise RuntimeError("Pairwise row count is invalid")
    if statistics["classification_summary"]["image_count"] != expected_images:
        raise RuntimeError("Classification image count is invalid")
    if (
        statistics["classification_summary"]["vortex_count"]
        + statistics["classification_summary"]["non_vortex_count"]
        != expected_images
    ):
        raise RuntimeError("Classification counts do not sum to image count")

    for row in statistics["long_rows"]:
        if row["tp"] + row["fp"] != row["prediction_count"]:
            raise RuntimeError("TP+FP does not equal prediction_count")
        if row["tp"] + row["fn"] != row["gt_count"]:
            raise RuntimeError("TP+FN does not equal gt_count")
    for row in statistics["summary_rows"]:
        if row["image_count"] != expected_images or row["gt_count"] != expected_gt:
            raise RuntimeError("Per-map summary cardinality is invalid")
        if row["tp"] + row["fn"] != expected_gt:
            raise RuntimeError("Per-map TP+FN does not equal expected GT count")

    summary_by_map = {row["map"]: row for row in statistics["summary_rows"]}
    diagnostic_by_map = {row["map"]: row for row in statistics["diagnostic_rows"]}
    if set(summary_by_map) != set(MAP_ORDER) or set(diagnostic_by_map) != set(MAP_ORDER):
        raise RuntimeError("Summary or diagnostic map set is incomplete")
    for map_name in MAP_ORDER:
        selected = [row for row in statistics["long_rows"] if row["map"] == map_name]
        expected_values = {
            "image_count": len(selected),
            "gt_count": sum(row["gt_count"] for row in selected),
            "prediction_count": sum(row["prediction_count"] for row in selected),
            "tp": sum(row["tp"] for row in selected),
            "fp": sum(row["fp"] for row in selected),
            "fn": sum(row["fn"] for row in selected),
        }
        for field, expected_value in expected_values.items():
            if summary_by_map[map_name][field] != expected_value:
                raise RuntimeError("Summary does not reconcile with long rows")
        recomputed_metrics = metric_values(
            expected_values["tp"], expected_values["fp"], expected_values["fn"]
        )
        for field in ("precision", "recall", "f1"):
            if summary_by_map[map_name][field] != recomputed_metrics[field]:
                raise RuntimeError("Summary micro metric is invalid")
        for field in (
            "zero_prediction_image_count",
            "zero_tp_image_count",
            "full_frame_box_count",
            "border_touch_box_count",
            "fp_area_le_10",
            "fp_area_le_50",
            "fp_area_le_100",
            "fp_area_le_500",
            "fp_area_le_1000",
            "fp_area_gt_5000",
        ):
            if field == "zero_prediction_image_count":
                expected_value = sum(bool(row["zero_prediction"]) for row in selected)
            elif field == "zero_tp_image_count":
                expected_value = sum(bool(row["zero_tp"]) for row in selected)
            else:
                expected_value = sum(row[field] for row in selected)
            if diagnostic_by_map[map_name][field] != expected_value:
                raise RuntimeError("Diagnostic row does not reconcile with long rows")

    expected_prediction_count = sum(
        row["prediction_count"] for row in statistics["long_rows"]
    )
    if len(statistics["flat_predictions"]) != expected_prediction_count:
        raise RuntimeError("Flat prediction count does not reconcile")
    if sum(len(item["matches"]) for item in statistics["matching_details"]) != sum(
        row["tp"] for row in statistics["long_rows"]
    ):
        raise RuntimeError("Matching details do not reconcile with TP count")

    if len(statistics["group_rows"]) != 8:
        raise RuntimeError("Expected eight GT multiplicity rows")
    for map_name in MAP_ORDER:
        groups = [row for row in statistics["group_rows"] if row["map"] == map_name]
        if len(groups) != 2:
            raise RuntimeError("Each map requires single and multi rows")
        summary = summary_by_map[map_name]
        for field in ("image_count", "gt_count", "prediction_count", "tp", "fp", "fn"):
            if sum(row[field] for row in groups) != summary[field]:
                raise RuntimeError("GT group rows do not add back to summary")

    if sum(statistics["transition_counts"].values()) != expected_gt:
        raise RuntimeError("Transition counts do not sum to expected GT count")
    transition_keys = {
        (row["image_index"], row["filename"], row["gt_index"])
        for row in statistics["transition_rows"]
    }
    if len(transition_keys) != expected_gt:
        raise RuntimeError("GT transition keys are not unique")
    expected_groups = {
        ("single", "image_count"): 34,
        ("single", "gt_count"): 34,
        ("multi", "image_count"): 5,
        ("multi", "gt_count"): 11,
    }
    for row in statistics["group_rows"]:
        for (group, field), expected in expected_groups.items():
            if row["gt_group"] == group and row[field] != expected:
                raise RuntimeError("GT multiplicity cardinality is invalid")
    if len(statistics["classification_summary"]["vortex_images"]) != statistics["classification_summary"]["vortex_count"]:
        raise RuntimeError("Vortex classification list count is invalid")
    if len(statistics["classification_summary"]["non_vortex_images"]) != statistics["classification_summary"]["non_vortex_count"]:
        raise RuntimeError("Non-vortex classification list count is invalid")
    return True


def exclusive_output_path(output_dir, relative_path):
    target = safe_output_path(output_dir, relative_path)
    if target.exists():
        raise IntegrityError("Refusing to overwrite output: {}".format(target))
    return target


def save_json_exclusive(output_dir, relative_path, payload):
    target = exclusive_output_path(output_dir, relative_path)
    write_json(target, payload)
    return target


def save_npy_exclusive(output_dir, relative_path, array):
    target = exclusive_output_path(output_dir, relative_path)
    np.save(str(target), np.asarray(array))
    return target


def save_png_exclusive(output_dir, relative_path, array_u8):
    target = exclusive_output_path(output_dir, relative_path)
    Image.fromarray(np.asarray(array_u8, dtype=np.uint8)).save(str(target), format="PNG")
    return target


def write_csv_exclusive(output_dir, relative_path, rows):
    if not rows:
        raise RuntimeError("CSV rows cannot be empty")
    target = exclusive_output_path(output_dir, relative_path)
    fieldnames = list(rows[0].keys())
    with target.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return target


def validate_dataset(loc_root, box_path):
    records = parse_box_file(box_path)
    files = sorted([path for path in loc_root.iterdir() if path.is_file()], key=lambda p: p.name)
    if len(records) != 39 or len(files) != 39:
        raise RuntimeError("Dataset must contain exactly 39 records and 39 files")
    if any(path.suffix.lower() != ".jpg" for path in files):
        raise RuntimeError("loc_test contains a non-JPG or unexpected file")
    record_names = [record["filename"] for record in records]
    if len(record_names) != len(set(name.lower() for name in record_names)):
        raise RuntimeError("Annotation names are duplicated case-insensitively")
    file_names = [path.name for path in files]
    if set(name.lower() for name in record_names) != set(name.lower() for name in file_names):
        raise RuntimeError("Image and annotation filename sets differ")
    gt_count = sum(len(record["boxes"]) for record in records)
    if gt_count != 45:
        raise RuntimeError("GT count must be exactly 45")
    single_count = sum(len(record["boxes"]) == 1 for record in records)
    multi_count = sum(len(record["boxes"]) >= 2 for record in records)
    if single_count != 34 or multi_count != 5:
        raise RuntimeError("Expected 34 single-GT and 5 multi-GT images")
    return records


def validate_full_root_scope(full_root, output_dir):
    entries = list(Path(full_root).resolve().iterdir())
    if len(entries) != 1 or entries[0].resolve() != Path(output_dir).resolve():
        raise IntegrityError("outputs/full contains an unexpected sibling entry")
    return True


def main():
    args = parse_args()
    pilot_root = CODE_DIR.parent
    project_root = pilot_root.parents[2]
    full_root = (pilot_root / "outputs" / "full").resolve()
    reports_root = (pilot_root / "reports").resolve()
    output_dir = Path(args.output_dir).resolve()
    report_path = Path(args.report_path).resolve()
    ensure_within(output_dir, full_root)
    ensure_within(report_path, reports_root)
    if output_dir.parent != full_root:
        raise IntegrityError("Full output must be a direct child of outputs/full")
    if not output_dir.is_dir():
        raise IntegrityError("Launcher-created output directory is missing")
    if report_path.exists():
        raise IntegrityError("Result report already exists")

    loc_root = project_root / "data" / "Aurora" / "loc_test"
    box_path = project_root / "data" / "Aurora" / "box.txt"
    checkpoint_path = project_root / "VIT" / "result" / "p2_440_22" / "model_best.pth"
    records = validate_dataset(loc_root, box_path)
    validate_full_root_scope(full_root, output_dir)

    seed = 26
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = select_device(args.device)
    if str(device) != "cuda:0":
        raise RuntimeError("Full diagnostic requires cuda:0 to match smoke")

    model, classes, checkpoint_report = load_model(project_root, checkpoint_path, device)
    if classes != ["0", "1"]:
        raise RuntimeError("Checkpoint class order must be ['0','1']")
    semantic_by_folder = {"0": "non_vortex", "1": "vortex"}
    class_mapping = {
        "source": "checkpoint['classes']; frozen audited semantic convention",
        "imagefolder_classes": classes,
        "class_to_idx": {name: index for index, name in enumerate(classes)},
        "id_to_name": {str(index): name for index, name in enumerate(classes)},
        "semantic_by_folder": semantic_by_folder,
        "other_dataset_directories_scanned": False,
    }

    save_json_exclusive(output_dir, "checkpoint_load_report.json", checkpoint_report)
    save_json_exclusive(output_dir, "class_mapping.json", class_mapping)
    save_json_exclusive(
        output_dir,
        "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "opencv": cv2.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device": str(device),
            "seed": seed,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "dll_bootstrap": DLL_BOOTSTRAP,
        },
    )

    image_results = []
    attention_summary_records = []
    forward_count = 0
    visual_count = 0
    start_time = time.time()

    for zero_index, record in enumerate(records):
        image_index = zero_index + 1
        validate_full_root_scope(full_root, output_dir)
        validate_git_state(git_state(project_root))
        filename = record["filename"]
        image_path = loc_root / filename
        input_tensor, grayscale_u8, original_size = preprocess_image(image_path)
        if original_size != (440, 440):
            raise RuntimeError("Input image size changed")
        extracted = extract_four_maps_single_forward(model, input_tensor.to(device))
        forward_count += 1
        logits = [float(value) for value in extracted["logits"][0].tolist()]
        pred_cls = int(extracted["pred_cls"][0].item())
        pred_class_name = classes[pred_cls]
        pred_semantic = semantic_by_folder[pred_class_name]

        image_stem = "{:02d}_{}".format(image_index, Path(filename).stem)
        save_png_exclusive(output_dir, "{}/input_resized.png".format(image_stem), grayscale_u8)
        save_npy_exclusive(output_dir, "{}/saf_all.npy".format(image_stem), extracted["saf_all"].numpy())
        save_npy_exclusive(output_dir, "{}/saf_selected.npy".format(image_stem), extracted["saf_selected"].numpy())
        save_npy_exclusive(
            output_dir,
            "{}/spatial_attention_aggregated.npy".format(image_stem),
            extracted["spatial_attention"].numpy(),
        )
        save_npy_exclusive(output_dir, "{}/psa_aggregated.npy".format(image_stem), extracted["psa"].numpy())

        attention_payload = {
            "image_index": image_index,
            "filename": filename,
            "raw_spatial_attention": extracted["raw_spatial_attention_summaries"],
            "psa": extracted["psa_summaries"],
            "raw_full_matrices_saved": False,
        }
        save_json_exclusive(
            output_dir,
            "{}/attention_summaries.json".format(image_stem),
            attention_payload,
        )
        attention_summary_records.append(attention_payload)

        map_results = {}
        for map_name in MAP_ORDER:
            map_20 = tensor_to_numpy_2d(extracted["maps_20"][map_name])
            map_440_raw = tensor_to_numpy_2d(extracted["maps_440"][map_name])
            map_440, normalization = minmax_normalize(map_440_raw)
            binary, predictions, _labels = connected_component_boxes(map_440, threshold=0.2)
            matches = deterministic_match(predictions, record["boxes"], 0.5)

            prefix = "{}/{}".format(image_stem, map_name)
            save_npy_exclusive(output_dir, prefix + "_20.npy", map_20)
            save_npy_exclusive(output_dir, prefix + "_440_normalized.npy", map_440)
            save_png_exclusive(
                output_dir,
                prefix + "_heatmap.png",
                np.clip(np.rint(map_440 * 255.0), 0, 255).astype(np.uint8),
            )
            visual_count += 1
            save_png_exclusive(output_dir, prefix + "_binary.png", binary * 255)
            visual_count += 1
            boxes_target = exclusive_output_path(output_dir, prefix + "_boxes.png")
            overlay = draw_overlay(grayscale_u8, map_440, predictions, record["boxes"])
            if not cv2.imwrite(str(boxes_target), overlay):
                raise RuntimeError("Failed to write boxes visualization")
            visual_count += 1

            map_results[map_name] = {
                "map": map_name,
                "normalization": normalization,
                "threshold_type": "absolute_after_per_map_minmax",
                "threshold": 0.2,
                "threshold_comparison": ">=",
                "connectivity": 8,
                "minimum_component_area_pixels": 1,
                "box_coordinate_convention": "[x1,y1,x2_exclusive,y2_exclusive]",
                "iou_coordinate_convention": "continuous, no +1",
                "iou_match_condition": ">0.5",
                "predictions": predictions,
                "matches": matches,
                "constant_map": normalization["constant"],
            }

        image_result = {
            "image_index": image_index,
            "filename": filename,
            "input_path": str(image_path.resolve()),
            "original_size": list(original_size),
            "gt_source_line": record["line_number"],
            "gt_boxes": record["boxes"],
            "logits": logits,
            "pred_cls": pred_cls,
            "pred_class_name": pred_class_name,
            "pred_semantic": pred_semantic,
            "predicted_class_strategy": "predicted-class; never switched to GT class",
            "maps": map_results,
        }
        image_results.append(image_result)
        save_json_exclusive(
            output_dir,
            "{}/image_result.json".format(image_stem),
            image_result,
        )
        del extracted
        validate_git_state(git_state(project_root))
        validate_full_root_scope(full_root, output_dir)
        print("PROCESSED {}/39 {}".format(image_index, filename), flush=True)

    if forward_count != 39 or visual_count != 468:
        raise RuntimeError("Forward or visualization count is invalid")

    statistics = build_statistics(image_results)
    validate_full_statistics(image_results, statistics, expected_images=39, expected_gt=45)

    write_csv_exclusive(output_dir, "summary_metrics.csv", statistics["summary_rows"])
    write_csv_exclusive(output_dir, "per_image_metrics.csv", statistics["wide_rows"])
    write_csv_exclusive(
        output_dir,
        "per_image_per_map_metrics.csv",
        statistics["long_rows"],
    )
    write_csv_exclusive(
        output_dir,
        "diagnostic_counts_by_map.csv",
        statistics["diagnostic_rows"],
    )
    write_csv_exclusive(
        output_dir,
        "metrics_by_gt_multiplicity.csv",
        statistics["group_rows"],
    )
    write_csv_exclusive(
        output_dir,
        "m2_m3_gt_transitions.csv",
        statistics["transition_rows"],
    )
    write_csv_exclusive(
        output_dir,
        "pairwise_per_image_differences.csv",
        statistics["pairwise_rows"],
    )
    save_json_exclusive(
        output_dir,
        "predicted_boxes.json",
        {"predicted_boxes": statistics["flat_predictions"]},
    )
    save_json_exclusive(
        output_dir,
        "matching_details.json",
        {"matching_details": statistics["matching_details"]},
    )
    save_json_exclusive(
        output_dir,
        "classification_prediction_summary.json",
        statistics["classification_summary"],
    )

    attention_jsonl = exclusive_output_path(output_dir, "attention_summaries.jsonl")
    with attention_jsonl.open("x", encoding="utf-8", newline="\n") as handle:
        for record in attention_summary_records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    result_summary = {
        "experiment": "PILOT-39-FULL / P0-1B LEGACY SUBSET DIAGNOSTIC",
        "image_count": 39,
        "annotation_record_count": 39,
        "gt_count": 45,
        "single_gt_image_count": 34,
        "multi_gt_image_count": 5,
        "forward_count": forward_count,
        "training_count": 0,
        "visualization_count": visual_count,
        "device": str(device),
        "elapsed_seconds": time.time() - start_time,
        "summary_rows": statistics["summary_rows"],
        "diagnostic_rows": statistics["diagnostic_rows"],
        "group_rows": statistics["group_rows"],
        "transition_counts": statistics["transition_counts"],
        "classification_summary": statistics["classification_summary"],
        "pairwise_row_count": len(statistics["pairwise_rows"]),
        "transition_row_count": len(statistics["transition_rows"]),
        "long_metrics_row_count": len(statistics["long_rows"]),
        "wide_metrics_row_count": len(statistics["wide_rows"]),
        "report_path": str(report_path),
    }
    save_json_exclusive(output_dir, "full_result_summary.json", result_summary)

    # Read back cardinality and values before declaring worker success.
    def read_csv_rows(name):
        with (output_dir / name).open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    long_disk = read_csv_rows("per_image_per_map_metrics.csv")
    wide_disk = read_csv_rows("per_image_metrics.csv")
    transition_disk = read_csv_rows("m2_m3_gt_transitions.csv")
    pairwise_disk = read_csv_rows("pairwise_per_image_differences.csv")
    summary_disk = read_csv_rows("summary_metrics.csv")
    if len(long_disk) != 156 or len(wide_disk) != 39:
        raise RuntimeError("Long/wide CSV readback count failed")
    if len(transition_disk) != 45 or len(pairwise_disk) != 234:
        raise RuntimeError("Transition/pairwise CSV readback count failed")
    if len(summary_disk) != 4:
        raise RuntimeError("Summary CSV readback count failed")
    for summary_row in summary_disk:
        selected = [row for row in long_disk if row["map"] == summary_row["map"]]
        for field in ("prediction_count", "tp", "fp", "fn"):
            if int(summary_row[field]) != sum(int(row[field]) for row in selected):
                raise RuntimeError("Summary CSV values do not reconcile with long CSV")
    predicted_disk = json.loads(
        (output_dir / "predicted_boxes.json").read_text(encoding="utf-8")
    )
    if len(predicted_disk.get("predicted_boxes", [])) != sum(
        int(row["prediction_count"]) for row in long_disk
    ):
        raise RuntimeError("Predicted boxes JSON does not reconcile with long CSV")
    matching_disk = json.loads(
        (output_dir / "matching_details.json").read_text(encoding="utf-8")
    )
    if len(matching_disk.get("matching_details", [])) != 156:
        raise RuntimeError("Matching details JSON readback count failed")
    classification_disk = json.loads(
        (output_dir / "classification_prediction_summary.json").read_text(encoding="utf-8")
    )
    if (
        int(classification_disk["vortex_count"])
        + int(classification_disk["non_vortex_count"])
        != 39
    ):
        raise RuntimeError("Classification JSON readback count failed")

    save_json_exclusive(
        output_dir,
        "worker_completion.json",
        {
            "status": "success",
            "completed_image_count": 39,
            "forward_count": forward_count,
            "visualization_count": visual_count,
            "training_count": 0,
            "elapsed_seconds": time.time() - start_time,
        },
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
