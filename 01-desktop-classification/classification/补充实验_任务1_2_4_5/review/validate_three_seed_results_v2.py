"""V2 read-only numerical acceptance for all three newly trained serial models.

No torch import, CUDA, inference, threshold selection, or result modifications.
Only timestamped JSON acceptance reports are written in the C: review folder.
Undefined negative-only metrics on all-positive data are recorded as NA;
nonfinite values in applicable scores/logits/maps/timings are errors.
"""
from __future__ import annotations

import argparse
import collections
import csv
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np

SUPPLEMENT = Path(__file__).resolve().parents[1]
RESULTS = Path(r"D:\CodexExperiments\classification\20261014_tasks1245")
MAPS = ("M0_SAF_only", "M1_SA_x_SAF", "M2_PSA_only", "M3_PSA_x_SAF")
SCOPES = ("classification_forward", "localization_forward_four_maps", "localization_with_postprocess")
SEEDS = (26, 42, 2026)
VARIANTS = ("spatial_only", "channel_only", "spatial_channel", "parallel_spatial_channel")
CONDITIONS = ("clean", "noise_1", "noise_2", "noise_3",
              *(f"{family}_{direction}_{level}" for family in ("brightness", "contrast")
                for direction in ("decrease", "increase") for level in (1, 2, 3)),
              "blur_1", "blur_2", "blur_3")
NA_NEGATIVE = ("negative_map_false_positive_rate", "mean_fp_per_negative_image",
               "negative_classifier_fpr", "negative_gated_map_false_positive_rate")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def case_id(path):
    return hashlib.sha256(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:16]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = set(reader.fieldnames or [])
    # robust localization_summary is emitted by merging the condition spec
    # (name/family/severity/...) with map summaries; it has name, not condition.
    # Normalize the alias in memory only. Both columns, if present, must agree.
    if "name" in fields and "condition" in fields:
        if any(row["name"] != row["condition"] for row in rows):
            raise ValueError("Conflicting name/condition aliases in " + str(path))
    elif "name" in fields and Path(path).name in {"classification_summary.csv", "localization_summary.csv"}:
        for row in rows:
            row["condition"] = row["name"]
    return rows


class Audit:
    def __init__(self):
        self.errors, self.not_applicable, self.check_count = [], [], 0

    def check(self, condition, name, path, detail=""):
        self.check_count += 1
        if not condition:
            self.errors.append({"check": name, "path": str(path), "detail": str(detail)})
        return bool(condition)

    def close(self, actual, expected, name, path, tolerance=1e-10):
        try:
            actual, expected = float(actual), float(expected)
            valid = math.isfinite(actual) and math.isfinite(expected) and math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance)
        except (ValueError, TypeError):
            valid = False
        return self.check(valid, name, path, f"actual={actual}; expected={expected}")

    def number(self, row, key, path, nullable=False, low=None, high=None):
        value = row.get(key)
        if nullable and (value in (None, "") or str(value).lower() in {"nan", "none"}):
            self.not_applicable.append({"path": str(path), "field": key, "reason": "undefined denominator under this cohort"})
            return None
        try:
            result = float(value)
        except (ValueError, TypeError):
            self.check(False, "required numeric field", path, f"{key}={value}")
            return None
        valid = math.isfinite(result) and (low is None or result >= low) and (high is None or result <= high)
        self.check(valid, "finite/range", path, f"{key}={value}; bounds={low},{high}")
        return result if valid else None

    def attempt(self, name, path, function):
        try:
            return function()
        except Exception as error:
            self.check(False, name, path, f"{type(error).__name__}: {error}")
            return None

    def save(self, directory, prefix="three_seed_acceptance_v2"):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        name = prefix + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json"
        path = directory / name
        payload = {"status": "passed" if not self.errors else "failed", "check_count": self.check_count,
                   "errors": self.errors, "not_applicable": self.not_applicable,
                   "time": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                   "no_gpu_or_inference": True, "auditor_sha256": sha(__file__)}
        with path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        return path


def counts(row):
    return tuple(int(row[k]) for k in ("tp", "fp", "fn"))


def pooled(rows):
    tp, fp, fn = (sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn"))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "prediction_count": tp + fp, "gt_count": tp + fn, "image_count": len(rows)}


def check_detection_row(audit, row, path):
    for field in ("tp", "fp", "fn", "gt_count", "prediction_count"):
        value = audit.number(row, field, path, low=0)
        audit.check(value is not None and value == int(value), "integer box count", path, field)
    tp, fp, fn = counts(row)
    audit.check(tp + fp == int(row["prediction_count"]) and tp + fn == int(row["gt_count"]), "box count identities", path)
    for field, expected in pooled([row]).items():
        if field in ("precision", "recall", "f1"):
            audit.close(row[field], expected, "ratio from counts: " + field, path)


def compare_pooled(audit, actual, rows, path):
    for field, expected in pooled(rows).items():
        audit.close(actual[field], expected, "pooled " + field, path)


def exact_iou(a, b):
    a, b = [Fraction(str(v)) for v in a], [Fraction(str(v)) for v in b]
    intersection = max(Fraction(0), min(a[2],b[2])-max(a[0],b[0])) * max(Fraction(0),min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection/union if union > 0 else Fraction(0)


def maximum_match_count(predictions, boxes):
    """Independent augmenting-path cardinality gate; no greedy matching."""
    neighbors = [[p for p,pred in enumerate(predictions) if exact_iou(pred["box"],box) > Fraction("0.5")]
                 for box in boxes]
    matched = {}
    def augment(gt, visited):
        for pred in neighbors[gt]:
            if pred in visited:
                continue
            visited.add(pred)
            if pred not in matched or augment(matched[pred], visited):
                matched[pred] = gt
                return True
        return False
    return sum(augment(gt,set()) for gt in range(len(boxes)))


def checkpoint_expected(destination):
    seed = int(Path(destination).name.split("_")[-1])
    root = Path(destination).parents[1]
    metric = read_json(root / "training/spatial_channel" / f"seed_{seed:04d}/best_metrics.json")
    return metric["checkpoint_sha256"]


def audit_localization(audit, directory, expected_count=39, expected_gt=45,
                       expected_complete=True, deep_cache=True):
    directory = Path(directory)
    if not directory.exists():
        audit.check(not expected_complete, "localization directory exists", directory)
        return None
    config = read_json(directory / "config.json")
    destination = directory.parent if directory.parent.name.startswith("trained_spatial_channel_seed_") else directory.parents[2]
    audit.check(config.get("checkpoint", {}).get("checkpoint_sha256") == checkpoint_expected(destination), "correct new checkpoint", directory)
    audit.check(config.get("class_strategy") == "fixed" and config.get("target_class") == 1,
                "fixed vortex target class", directory)
    audit.check(config.get("heatmap_threshold") == .2 and config.get("iou_threshold") == .5, "default thresholds", directory)
    inputs = {r["id"]: r for r in config["input_manifest"]}
    audit.check(len(inputs) == expected_count and len(inputs) == len(config["input_manifest"]), "localization unique inputs", directory)
    audit.check(sum(len(r["boxes"]) for r in inputs.values()) == expected_gt, "localization GT total", directory)
    for identifier, row in inputs.items():
        audit.check(identifier == case_id(row["path"]) and sha(row["path"]) == row["sha256"], "localization input hash", row["path"])
    cache = directory / "cache"
    metadata = {}
    for path in sorted(cache.glob("*.json")):
        row = read_json(path)
        identifier = row["id"]
        audit.check(identifier in inputs and path.stem == identifier, "cache ID is declared", path)
        if identifier not in inputs:
            continue
        metadata[identifier] = row
        original = row["original_size"]
        source_size = inputs[identifier].get("box_coordinate_size") or original
        scale = [440 / source_size[0], 440 / source_size[1]]
        boxes = [[b[0]*scale[0], b[1]*scale[1], b[2]*scale[0], b[3]*scale[1]] for b in inputs[identifier]["boxes"]]
        audit.check(row["gt_boxes"] == boxes and row["selected_class"] == 1, "scaled GT and target class", path)
        logits = np.asarray(row["logits"], dtype=float)
        audit.check(logits.shape == (2,) and np.isfinite(logits).all(), "finite logits", path)
        audit.check(row["pred_cls"] == int(logits.argmax()), "classification argmax", path)
        if deep_cache:
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as arrays:
                audit.check(set(arrays.files) == set(MAPS), "four cached maps", path)
                for name in MAPS:
                    value = arrays[name]
                    audit.check(value.shape == (440, 440) and np.isfinite(value).all()
                                and value.min() >= 0 and value.max() <= 1.000001, "heatmap shape/finite/bounds", path, name)
    complete = (directory / "completion.json").exists()
    if not complete and not expected_complete:
        return None
    audit.check(complete, "localization completion marker", directory)
    audit.check(len(metadata) == expected_count, "complete localization caches", directory)
    rows = read_csv(directory / "per_image_metrics.csv")
    summary = read_csv(directory / "summary_metrics.csv")
    audit.check(len(rows) == expected_count * 4 and len(summary) == 4, "localization row counts", directory)
    audit.check(len({(r["id"], r["map"]) for r in rows}) == len(rows), "unique per-image map keys", directory)
    for row in rows:
        check_detection_row(audit, row, directory)
        audit.check(row["id"] in metadata and row["map"] in MAPS, "metric references cache", directory)
        if row["id"] in metadata:
            audit.check(int(row["gt_count"]) == len(metadata[row["id"]]["gt_boxes"]), "metric GT count", directory)
        gate = int(int(row["pred_cls"]) == 1)
        for field in ("tp", "fp", "prediction_count"):
            audit.close(row["classifier_gated_" + field], int(row[field]) * gate, "classification-gated " + field, directory)
        audit.close(row["classifier_gated_fn"], int(row["gt_count"]) - int(row["tp"]) * gate, "gated FN", directory)
    for row in summary:
        selected = [r for r in rows if r["map"] == row["map"]]
        compare_pooled(audit, row, selected, directory)
        negatives = [r for r in selected if int(r["gt_count"]) == 0]
        for field in NA_NEGATIVE:
            audit.number(row, field, directory, nullable=not negatives, low=0)
        if negatives:
            audit.close(row["negative_classifier_fpr"], sum(int(r["pred_cls"]) == 1 for r in negatives)/len(negatives), "negative classifier FPR", directory)
            audit.close(row["negative_map_false_positive_rate"], sum(int(r["prediction_count"]) > 0 for r in negatives)/len(negatives), "negative map trigger fraction", directory)
            audit.close(row["mean_fp_per_negative_image"], sum(int(r["fp"]) for r in negatives)/len(negatives), "negative boxes per image", directory)
    details = read_json(directory / "matching_details.json")
    audit.check(len(details) == len(rows), "matching-detail cardinality", directory)
    for detail in details:
        matches = detail["matches"]
        audit.check(len(matches) == int(detail["tp"]), "match TP cardinality", directory)
        audit.check(len({m["component_id"] for m in matches}) == len(matches)
                    and len({m["gt_index"] for m in matches}) == len(matches), "one-to-one matching", directory)
        boxes = metadata[detail["id"]]["gt_boxes"]
        audit.check(len(matches) == maximum_match_count(detail["predictions"], boxes), "maximum matching cardinality", directory)
        for match in matches:
            audit.number(match, "iou", directory, low=0, high=1)
            exact = exact_iou(match["pred_box"],match["gt_box"])
            audit.check(exact > Fraction("0.5"), "strict rational IoU > .5", directory)
            audit.close(match["iou"],float(exact),"reported geometric IoU",directory)
    return rows, summary


def class_metrics(rows):
    matrix = [[0, 0], [0, 0]]
    for row in rows:
        matrix[int(row["label"])][int(row["pred_cls"])] += 1
    scores = []
    for index in (0, 1):
        tp = matrix[index][index]
        fp, fn = sum(matrix[j][index] for j in (0, 1))-tp, sum(matrix[index])-tp
        p, r = (tp/(tp+fp) if tp+fp else 0), (tp/(tp+fn) if tp+fn else 0)
        scores.append((p, r, 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0))
    correct = matrix[0][0]+matrix[1][1]
    return {"image_count": len(rows), "correct_count": correct, "accuracy": correct/len(rows),
            "macro_precision": statistics.mean(s[0] for s in scores),
            "macro_recall": statistics.mean(s[1] for s in scores), "macro_f1": statistics.mean(s[2] for s in scores),
            "negative_image_count": sum(matrix[0]), "negative_false_positive_count": matrix[0][1],
            "negative_classifier_fpr": matrix[0][1]/sum(matrix[0]) if sum(matrix[0]) else None}, matrix


def audit_classification(audit, directory, expected_complete=True):
    directory = Path(directory)
    if not directory.exists():
        audit.check(not expected_complete, "classification condition exists", directory)
        return None
    config = read_json(directory / "config.json")
    inputs = {r["id"]: r for r in config["inputs"]}
    audit.check(len(inputs) == 1095 and config.get("classes") == ["0", "1"], "classification inventory/classes", directory)
    audit.check(config.get("perturbation_seed") == 26, "fixed paired perturbation seed", directory)
    audit.check(config.get("checkpoint", {}).get("checkpoint_sha256") == checkpoint_expected(directory.parents[2]), "classification checkpoint", directory)
    path = directory / "predictions.json"
    if not path.exists():
        audit.check(not expected_complete, "classification predictions exist", path)
        return None
    rows = read_json(path)
    audit.check(len({r["id"] for r in rows}) == len(rows) and len(rows) <= 1095, "unique classification IDs", path)
    for row in rows:
        identifier = row["id"]
        audit.check(identifier in inputs, "declared prediction ID", path, identifier)
        if identifier not in inputs:
            continue
        audit.check(int(row["label"]) == int(inputs[identifier]["label"]) and row["id"] == case_id(row["path"]), "paired label/path", path)
        probabilities, logits = np.asarray(row["probabilities"]), np.asarray(row["logits"])
        audit.check(probabilities.shape == logits.shape == (2,) and np.isfinite(probabilities).all()
                    and np.isfinite(logits).all() and probabilities.min() >= 0 and probabilities.max() <= 1,
                    "finite classification vectors", path)
        audit.close(probabilities.sum(), 1, "probability sum", path, 2e-6)
        audit.check(row["pred_cls"] == int(probabilities.argmax()) == int(logits.argmax()), "classification argmax", path)
        audit.check(int(row["correct"]) == int(row["label"] == row["pred_cls"]), "classification correctness", path)
        audit.close(row["true_class_probability"], probabilities[int(row["label"])], "target probability", path)
    complete = (directory / "completion.json").exists()
    if not complete and not expected_complete:
        return None
    audit.check(complete and len(rows) == 1095, "classification completion/count", directory)
    summary = read_csv(directory / "summary.csv")
    csv_prediction = read_csv(directory / "per_image_classification.csv")
    audit.check(len(summary) == 1 and len(csv_prediction) == 1095, "classification CSV counts", directory)
    expected, matrix = class_metrics(rows)
    for field, value in expected.items():
        audit.close(summary[0][field], value, "classification aggregate " + field, directory)
    audit.check(json.loads(summary[0]["confusion_matrix"]) == matrix, "classification confusion matrix", directory)
    return rows, summary[0]


def audit_robustness(audit, destination, expected_complete=True, deep_cache=True):
    destination = Path(destination)
    directory = destination / "robustness"
    if not directory.exists():
        audit.check(not expected_complete, "robustness directory exists", directory)
        return
    config = read_json(directory / "config.json")
    audit.check(config.get("seed") == 26 and config.get("target_class") == 1, "robustness fixed perturbation seed/target", directory)
    audit.check([c["name"] for c in config["conditions"]] == list(CONDITIONS), "all 19 conditions", directory)
    class_results, loc_results = {}, {}
    for condition in CONDITIONS:
        c = audit.attempt("classification condition audit", directory / condition,
                          lambda condition=condition: audit_classification(audit, directory / "classification" / condition, expected_complete))
        l = audit.attempt("localization condition audit", directory / condition,
                          lambda condition=condition: audit_localization(audit, directory / "localization" / condition,
                                                                         expected_complete=expected_complete, deep_cache=deep_cache))
        if c is not None:
            class_results[condition] = c
        if l is not None:
            loc_results[condition] = l
    complete = (directory / "completion.json").exists()
    if not complete and not expected_complete:
        return
    audit.check(complete and len(class_results) == len(loc_results) == 19, "all robustness completion markers", directory)
    if len(class_results) != 19 or len(loc_results) != 19:
        return
    expected_counts = {"classification_summary.csv": 19, "localization_summary.csv": 76,
                       "paired_classification_summary.csv": 18, "paired_localization_summary.csv": 72,
                       "paired_classification_per_image.csv": 19710, "paired_localization_per_image.csv": 2808,
                       "reviewed_difficulty_group_metrics.csv": 9}
    tables = {name: read_csv(directory / name) for name in expected_counts}
    for name, count in expected_counts.items():
        audit.check(len(tables[name]) == count, "robustness summary row count", directory / name, f"expected={count}")
    clean = {r["id"]: r for r in class_results["clean"][0]}
    clean_loc = {(r["id"], r["map"]): r for r in loc_results["clean"][0]}
    base_fixed = read_csv(destination / "localization_fixed_vortex/per_image_metrics.csv")
    audit.check({(r["id"], r["map"]): counts(r) for r in base_fixed} == {k: counts(r) for k, r in clean_loc.items()}, "clean localization matches default", directory)
    metric = read_json(destination.parents[1] / "training/spatial_channel" / f"seed_{int(destination.name.split('_')[-1]):04d}/best_metrics.json")
    audit.close(class_results["clean"][1]["accuracy"], metric["accuracy"], "clean best accuracy", directory)
    audit.check(json.loads(class_results["clean"][1]["confusion_matrix"]) == metric["confusion_matrix"], "clean best confusion matrix", directory)
    for condition in CONDITIONS:
        cls_rows, cls_summary = class_results[condition]
        cur = {r["id"]: r for r in cls_rows}
        audit.check(cur.keys() == clean.keys(), "paired classification inventory", directory, condition)
        audit.check(all(cur[k]["label"] == clean[k]["label"] for k in clean), "paired labels", directory, condition)
        reported = [r for r in tables["classification_summary.csv"] if r["condition"] == condition]
        audit.check(len(reported) == 1, "unique classification condition summary", directory, condition)
        if reported:
            for field in ("image_count", "correct_count", "accuracy", "macro_f1", "negative_classifier_fpr"):
                audit.close(reported[0][field], cls_summary[field], "combined classification " + field, directory)
        loc_rows, loc_summary = loc_results[condition]
        cur_loc = {(r["id"], r["map"]): r for r in loc_rows}
        audit.check(cur_loc.keys() == clean_loc.keys(), "paired localization inventory", directory, condition)
        for actual in [r for r in tables["localization_summary.csv"] if r["condition"] == condition]:
            compare_pooled(audit, actual, [r for r in loc_rows if r["map"] == actual["map"]], directory)
        if condition == "clean":
            continue
        pairs = [r for r in tables["paired_classification_per_image.csv"] if r["condition"] == condition]
        audit.check(len(pairs) == 1095 and {r["id"] for r in pairs} == clean.keys(), "paired classification rows", directory, condition)
        for pair in pairs:
            a, b = clean[pair["id"]], cur[pair["id"]]
            for field, expected in (("clean_correct", a["correct"]), ("corrupt_correct", b["correct"]),
                                    ("correct_difference", b["correct"]-a["correct"]),
                                    ("true_probability_difference", b["true_class_probability"]-a["true_class_probability"])):
                audit.close(pair[field], expected, "paired class " + field, directory)
        psummary = [r for r in tables["paired_classification_summary.csv"] if r["condition"] == condition]
        audit.check(len(psummary) == 1, "unique paired classification summary", directory, condition)
        if psummary:
            audit.close(psummary[0]["accuracy_difference"], float(cls_summary["accuracy"])-float(class_results["clean"][1]["accuracy"]), "paired accuracy difference", directory)
            for field in ("accuracy_difference_ci_low", "accuracy_difference_ci_high", "probability_difference"):
                audit.number(psummary[0], field, directory, low=-1, high=1)
            audit.number(psummary[0], "mcnemar_exact_p", directory, low=0, high=1)
        lpairs = [r for r in tables["paired_localization_per_image.csv"] if r["condition"] == condition]
        audit.check(len(lpairs) == 156 and {(r["id"], r["map"]) for r in lpairs} == clean_loc.keys(), "paired localization rows", directory, condition)
        for pair in lpairs:
            key = pair["id"], pair["map"]
            for prefix, source in (("clean", clean_loc[key]), ("corrupt", cur_loc[key])):
                for field in ("tp", "fp", "fn", "f1"):
                    audit.close(pair[prefix+"_"+field], source[field], "paired localization counts/scores", directory)
        for row in [r for r in tables["paired_localization_summary.csv"] if r["condition"] == condition]:
            a = pooled([r for r in loc_results["clean"][0] if r["map"] == row["map"]])
            b = pooled([r for r in loc_rows if r["map"] == row["map"]])
            audit.close(row["pooled_f1_difference"], b["f1"]-a["f1"], "paired pooled F1 difference", directory)
            for field in ("f1_difference_ci_low", "f1_difference_ci_high"):
                audit.number(row, field, directory, low=-1, high=1)
    labels = read_csv(SUPPLEMENT / "labels/difficulty_manifest_ai.csv")
    status = read_json(directory / "difficulty_status.json")
    audit.check("AI visual screening" in status.get("source_type", "") and status.get("reviewers"), "AI label provenance", directory)
    for row in tables["reviewed_difficulty_group_metrics.csv"]:
        metrics = json.loads(row["metrics"])
        selected_ids = {r["id"] for r in labels if r["split"] == row["split"] and r.get(row["group"]) == "1" and r.get("reviewed") == "1"}
        audit.check("AI" in row["source_type"], "group AI provenance", directory)
        if row["split"] == "classification":
            expected, _ = class_metrics([r for r in class_results["clean"][0] if r["id"] in selected_ids])
            for field in ("image_count", "accuracy", "negative_classifier_fpr"):
                audit.close(metrics[field], expected[field], "scene group " + field, directory)
        else:
            selected = [r for r in loc_results["clean"][0] if r["id"] in selected_ids and r["map"] == row["map"]]
            compare_pooled(audit, metrics, selected, directory)


def audit_thresholds(audit, destination):
    directory = destination / "sensitivity"
    config, completion = read_json(directory / "config.json"), read_json(directory / "completion.json")
    audit.check(config["heatmap_thresholds"] == [round(i*.05, 2) for i in range(1, 11)]
                and config["iou_thresholds"] == [round(i*.1, 1) for i in range(1, 10)]
                and completion.get("no_selected_test_threshold") is True, "fixed diagnostic grid", directory)
    rows, summary = read_csv(directory / "threshold_grid_per_image.csv"), read_csv(directory / "threshold_grid.csv")
    audit.check(len(rows) == 14040 and len(summary) == 360, "threshold grid cardinality", directory)
    keys = {(r["id"], r["map"], float(r["heatmap_threshold"]), float(r["iou_threshold"])) for r in rows}
    audit.check(len(keys) == 14040, "unique threshold keys", directory)
    groups = collections.defaultdict(list)
    for row in rows:
        check_detection_row(audit, row, directory)
        groups[(row["map"], float(row["heatmap_threshold"]), float(row["iou_threshold"]))].append(row)
    expected = {(m, round(h*.05, 2), round(i*.1, 1)) for m in MAPS for h in range(1,11) for i in range(1,10)}
    audit.check(set(groups) == expected, "complete threshold Cartesian product", directory)
    summaries = {}
    for row in summary:
        key = row["map"], float(row["heatmap_threshold"]), float(row["iou_threshold"])
        summaries[key] = row
        compare_pooled(audit, row, groups[key], directory)
    for name in MAPS:
        for h in range(1,11):
            points = [summaries[(name,round(h*.05,2),round(i*.1,1))] for i in range(1,10)]
            audit.check(all(int(a["tp"]) >= int(b["tp"]) and int(a["prediction_count"]) == int(b["prediction_count"])
                            for a,b in zip(points,points[1:])), "IoU monotonic TP, fixed predictions", directory)
    fixed = read_csv(destination / "localization_fixed_vortex/summary_metrics.csv")
    for row in fixed:
        for field in ("tp", "fp", "fn", "precision", "recall", "f1"):
            audit.close(summaries[(row["map"],.2,.5)][field], row[field], "grid paper-point consistency", directory)


def audit_complexity(audit, directory, structural_variant=None):
    config, completion = read_json(directory / "protocol.json"), read_json(directory / "completion.json")
    rows, samples = read_csv(directory / "complexity_summary.csv"), read_csv(directory / "latency_samples.csv")
    scopes = ("classification_forward",) if structural_variant else SCOPES
    audit.check(set(completion["scopes"]) == set(scopes) and len(rows) == len(scopes) and len(samples) == 100*len(scopes), "complexity scope/count", directory)
    audit.check(config["input_shape"] == [1,1,440,440] and config["dtype"] == "torch.float32" and config["autocast"] is False, "complexity input/precision", directory)
    audit.check(config["hardware"] == "NVIDIA GeForce RTX 2060" and config["device"] in ("cuda", "cuda:0"), "complexity matched device", directory)
    operators = read_json(directory / "flop_operator_details.json")
    expected_parameters = 25683458 if structural_variant in ("spatial_only", "channel_only") else 34096642
    for row in rows:
        scope = row["scope"]
        audit.check(scope in scopes and int(row["parameters"]) == expected_parameters, "complexity scope/params", directory)
        audit.check(row["attention_matmul_covered"] == "True" and not operators[scope]["unsupported_fused_attention_operators"], "custom attention FLOP coverage", directory)
        audit.check(int(row["counted_flops"]) == sum(operators[scope]["flops_by_operator"].values()), "operator FLOP sum", directory)
        audit.check(int(row["counted_flops"]) > 0 and int(row["counted_macs"]) > 0, "positive resource counts", directory)
        times = [float(r["time_ms"]) for r in samples if r["scope"] == scope]
        audit.check(len(times) == 100 and all(math.isfinite(t) and t > 0 for t in times), "100 finite positive latency repetitions", directory)
        audit.check(int(row["warmup_count"]) == 20 and int(row["repetition_count"]) == 100, "warmup/repetition protocol", directory)
        expected = {"mean_ms": statistics.mean(times), "std_ms": statistics.stdev(times), "median_ms": statistics.median(times),
                    "p90_ms": float(np.quantile(times,.9)), "min_ms": min(times), "max_ms": max(times)}
        for field, value in expected.items():
            audit.close(row[field], value, "latency aggregate " + field, directory, 1e-7)


def audit_training(audit, root):
    for variant in VARIANTS:
        for seed in SEEDS:
            directory = root / "training" / variant / f"seed_{seed:04d}"
            def check_one(directory=directory, variant=variant, seed=seed):
                status, config = read_json(directory / "run_status.json"), read_json(directory / "resolved_config.json")
                audit.check(status.get("status") == "completed" and status.get("completed_epoch") == config.get("epochs") == 100, "100-epoch training complete", directory)
                history = read_csv(directory / "epoch_metrics.csv")
                audit.check([int(r["epoch"]) for r in history] == list(range(1,101)), "continuous 100 training epochs", directory)
                for row in history:
                    for field, value in row.items():
                        if str(value).lower() in {"nan", "inf", "-inf", "infinity", "-infinity"}:
                            audit.check(False, "finite training history", directory, field)
                for kind in ("best", "final"):
                    metric = read_json(directory / (kind+"_metrics.json"))
                    audit.check(metric == status[kind] and metric.get("strict_reload") is True and metric["samples"] == 1095, "formal strict-reload metrics", directory)
                    audit.check(metric["checkpoint_sha256"] == sha(directory / (kind+".pt")), "formal checkpoint hash", directory)
                    for field in ("accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy", "roc_auc"):
                        audit.number(metric, field, directory, low=0, high=1)
                    audit.number(metric, "loss", directory, low=0)
                    predictions = read_csv(directory / (kind+"_predictions.csv"))
                    audit.check(len(predictions) == 1095 and len({r["relative_path"] for r in predictions}) == 1095, "formal prediction inventory", directory)
                    audit.close(metric["accuracy"], sum(r["true_id"] == r["predicted_id"] for r in predictions)/1095, "formal accuracy from predictions", directory)
                    for row in predictions:
                        for field in ("probability_0", "probability_1", "logit_0", "logit_1"):
                            audit.number(row, field, directory)
            audit.attempt("training run audit", directory, check_one)


def run_audit(root=RESULTS, report_directory=None, deep_cache=True):
    root, report_directory = Path(root), Path(report_directory or SUPPLEMENT / "review")
    audit = Audit()
    audit_training(audit, root)
    for seed in SEEDS:
        destination = root / "new_models" / f"trained_spatial_channel_seed_{seed}"
        print(f"AUDIT seed={seed} localization/threshold/robustness/complexity", flush=True)
        audit.attempt("fixed localization", destination, lambda: audit_localization(audit, destination / "localization_fixed_vortex", deep_cache=deep_cache))
        audit.attempt("threshold scan", destination, lambda: audit_thresholds(audit, destination))
        audit.attempt("robustness", destination, lambda: audit_robustness(audit, destination, deep_cache=deep_cache))
        audit.attempt("negative diagnostic", destination, lambda: audit_localization(audit, destination / "strong_arc_negative_diagnostic", 40, 0, deep_cache=deep_cache))
        audit.attempt("three-scope complexity", destination, lambda: audit_complexity(audit, destination / "complexity"))
        for filename in ("evaluation_checks.json", "localization_audit.json"):
            audit.attempt("model/protocol gate", destination / filename,
                          lambda filename=filename: audit.check(read_json(destination / filename).get("status") == "passed", "gate passed", destination / filename))
    for variant in VARIANTS:
        directory = root / "structural_complexity" / variant
        audit.attempt("structural complexity", directory, lambda directory=directory, variant=variant: audit_complexity(audit, directory, variant))
    path = audit.save(report_directory)
    print(json.dumps({"acceptance": "passed" if not audit.errors else "failed", "errors": len(audit.errors), "report": str(path)}, ensure_ascii=True), flush=True)
    return {"errors": audit.errors, "report_path": str(path), "check_count": audit.check_count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--report-dir", type=Path, default=SUPPLEMENT / "review")
    parser.add_argument("--skip-deep-cache", action="store_true", help="Still validate all numeric tables; omit decompression of every NPZ")
    args = parser.parse_args()
    result = run_audit(args.output_root, args.report_dir, deep_cache=not args.skip_deep_cache)
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
