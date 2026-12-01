"""Independent, CPU-only audit of the completed frozen historical39 CV.

Run --check-script for synthetic algorithm fixtures only.  With no arguments,
the status must already be complete; this script never trains, performs GPU
work, changes source/results, or issues engineering acceptance receipts.
Its only persistent write is review/cv_result_audit.json after a completed run.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import copy
import csv
import hashlib
import json
import math
import re
import statistics
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/legacy39_cv"
OUTPUT = ROOT / "review/cv_result_audit.json"
SEEDS = (26, 42, 2026)
ARMS = ("box_pretrained", "geometry_pretrained")
SOURCE_SHA = {
    "box_pretrained": "e599f432048402d6bd7dc1c838d44e7ec59628cd4bba91fa4fb012d579f521e9",
    "geometry_pretrained": "79e8d0e3460b8ca77fce9103a743bceb391b6456a19c8e4dde4eaae3f8115b6a",
}
ANNOTATION_SOURCE = "existing provided box annotation; user-authorized reuse; not new expert review"
PREPROCESS = "PIL RGB; direct bilinear resize to 224x224; [0,1]; no augmentation"
SCOPE = ("Internal exploratory OOF reanalysis of historically seen positive images and provided boxes. "
         "Filename dates are temporal proxies, not confirmed independent physical events. "
         "Three seeds are fine-tuning seeds from the same fixed source per arm, not three pretraining runs.")


class AuditFailure(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise AuditFailure(message)


def read_json(path):
    def reject(value):
        raise AuditFailure("Nonfinite JSON constant: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=reject)


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def same_number(actual, expected, message, atol=1e-10, rtol=1e-9):
    if expected is None:
        require(actual is None, message + ": expected null")
    else:
        require(not isinstance(actual, bool) and isinstance(actual, (int, float))
                and math.isfinite(actual) and math.isclose(actual, expected, abs_tol=atol, rel_tol=rtol),
                message + f": {actual!r} != {expected!r}")


def same_array(actual, expected, message, atol=1e-8, rtol=1e-8):
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    require(actual.shape == expected.shape and np.isfinite(actual).all()
            and np.isfinite(expected).all() and np.allclose(actual, expected, atol=atol, rtol=rtol), message)


def independent_iou(predictions, boxes):
    """Scalar continuous xyxy arithmetic, independently of the engine matrix code."""
    values = []
    for p in predictions:
        a = [float(p[k]) for k in ("x1", "y1", "x2", "y2")] if isinstance(p, dict) else p
        line = []
        for b in boxes:
            iw = max(0., min(a[2], b[2]) - max(a[0], b[0]))
            ih = max(0., min(a[3], b[3]) - max(a[1], b[1]))
            inter = iw * ih
            union = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
            union += max(0., b[2] - b[0]) * max(0., b[3] - b[1]) - inter
            line.append(inter / max(union, 1e-12))
        values.append(line)
    return np.asarray(values, dtype=np.float64).reshape(len(predictions), len(boxes))


def dp_assignment(overlaps, threshold):
    """GT-bitmask DP: maximize cardinality, then IoU sum, no Hungarian reuse."""
    overlaps = np.asarray(overlaps, dtype=np.float64)
    require(overlaps.ndim == 2 and np.isfinite(overlaps).all(), "Malformed DP overlaps")
    npred, ngt = overlaps.shape
    require(ngt <= 20 and npred <= 10, "Unexpectedly large matching instance")
    # Each stage consumes one prediction, which can be skipped or paired once.
    states = {0: (0., ())}
    for pi in range(npred):
        after = dict(states)
        for mask, (total, pairs) in states.items():
            for gi in range(ngt):
                if not (mask & (1 << gi)) and overlaps[pi, gi] > threshold:
                    next_mask = mask | (1 << gi)
                    next_total = total + float(overlaps[pi, gi])
                    if next_mask not in after or next_total > after[next_mask][0]:
                        after[next_mask] = (next_total, pairs + ((pi, gi),))
        states = after
    mask, (total, pairs) = max(states.items(), key=lambda item: (item[0].bit_count(), item[1][0]))
    return {"tp": mask.bit_count(), "fp": npred - mask.bit_count(),
            "fn": ngt - mask.bit_count(), "gt_count": ngt,
            "best_iou_sum": total, "independent_pairs": pairs}


def pooled(rows):
    tp, fp, fn, gt = [sum(int(row[key]) for row in rows) for key in ("tp", "fp", "fn", "gt_count")]
    return {"tp": tp, "fp": fp, "fn": fn, "gt_count": gt,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / gt if gt else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if gt else None}


def check_metrics(actual, expected, context):
    for key in ("tp", "fp", "fn", "gt_count"):
        require(type(actual.get(key)) is int and actual[key] == expected[key], context + " count " + key)
    for key in ("precision", "recall", "f1"):
        same_number(actual.get(key), expected[key], context + " " + key)


def expected_samples(records, seed):
    result = []
    for step in range(1, 601):
        generator = np.random.default_rng(np.random.SeedSequence([seed, step, 9173]))
        indices = generator.choice(len(records), size=4, replace=len(records) < 4)
        result.append({"step": step, "sample_ids": [records[int(i)]["id"] for i in indices]})
    return result


def tensor_state_hash(state, names=None):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if names is not None and name not in names:
            continue
        require(isinstance(tensor, torch.Tensor), "State value is not a tensor: " + name)
        require(torch.isfinite(tensor).all().item(), "Nonfinite model state: " + name)
        array = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(array.dtype).encode())
        h.update(str(array.shape).encode()); h.update(array.tobytes())
    return h.hexdigest()


def native_boxes(predictions, width, height, threshold=None):
    require(isinstance(predictions, list) and len(predictions) <= 10, "Malformed prediction count")
    previous = float("inf")
    for prediction in predictions:
        require(isinstance(prediction, dict), "Malformed prediction")
        numbers = [prediction[k] for k in ("x1", "y1", "x2", "y2", "score")]
        require(all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)
                    for x in numbers), "Nonfinite prediction")
        x1, y1, x2, y2, score = numbers
        require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and 0 <= score <= 1,
                "Prediction outside image or score bounds")
        require(score <= previous + 1e-8, "Predictions not in descending score order")
        require(threshold is None or score >= threshold, "Prediction below fixed score threshold")
        previous = score


def independent_nms(candidates, score_threshold, nms_threshold):
    """Independent scalar NMS on saved input224 float32 box coordinates.

    The production decoder uses float32 tensor IoU for NMS, whereas final
    matching uses native-coordinate float64. Preserve those distinct numeric
    boundaries so a value rounding to exactly0.3 is not falsely rejected.
    """
    def nms_iou(a, b):
        a = np.asarray([a[k] for k in ("x1", "y1", "x2", "y2")], dtype=np.float32)
        b = np.asarray([b[k] for k in ("x1", "y1", "x2", "y2")], dtype=np.float32)
        intersection = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), np.float32(0)).prod()
        union = np.maximum(a[2:] - a[:2], np.float32(0)).prod()
        union += np.maximum(b[2:] - b[:2], np.float32(0)).prod()
        union -= intersection
        return intersection / max(union, np.float32(1e-12))
    kept = []
    for candidate in candidates:
        if candidate["score"] < score_threshold:
            continue
        if any(nms_iou(candidate, p) > np.float32(nms_threshold) for p in kept):
            continue
        kept.append(candidate)
    return kept


def check_predictions(actual, expected, context):
    require(len(actual) == len(expected), context + " prediction count")
    for i, (a, b) in enumerate(zip(actual, expected)):
        for key in ("x1", "y1", "x2", "y2", "score"):
            same_number(a[key], b[key], context + f" prediction{i}.{key}", atol=1e-6, rtol=1e-7)


def recompute_gt_scores(probability, boxes, width, height):
    # Explicit loops avoid using the original vector-mask implementation.
    scores = []
    for x1, y1, x2, y2 in boxes:
        xs = [i for i in range(56) if x1 <= (i + .5) * width / 56. < x2]
        ys = [i for i in range(56) if y1 <= (i + .5) * height / 56. < y2]
        fallback = not xs or not ys
        if fallback:
            xs = [min(55, int((x1 + x2) * 28. / width))]
            ys = [min(55, int((y1 + y2) * 28. / height))]
        values = [float(probability[y, x]) for y in ys for x in xs]
        scores.append({"max_score": max(values), "mean_score": math.fsum(values) / len(values),
                       "sampled_cells": len(values), "subcell_center_fallback": bool(fallback)})
    return scores


def fixtures():
    value = dp_assignment(np.array([[.99, .45], [.45, 0.]]), .4)
    require(value["tp"] == 2 and value["best_iou_sum"] == .9, "DP cardinality fixture")
    require(dp_assignment(np.array([[.5]]), .5)["tp"] == 0, "Strict threshold fixture")
    require(dp_assignment(np.empty((0, 2)), .5)["fn"] == 2, "No-prediction fixture")
    require(dp_assignment(np.empty((2, 0)), .5)["fp"] == 2, "No-GT fixture")
    overlap = independent_iou([[0, 0, 10, 10]], [[0, 0, 20, 10]])
    same_number(float(overlap[0, 0]), .5, "IoU fixture")
    require(pooled([dict(tp=0, fp=2, fn=0, gt_count=0)])["f1"] is None, "Negative-only F1 fixture")
    require(pooled([])["precision"] is None and pooled([])["f1"] is None, "Empty F1 fixture")
    same_number(pooled([dict(tp=1, fp=0, fn=0, gt_count=1), dict(tp=0, fp=8, fn=1, gt_count=1)])["f1"],
                2 / 11, "Pooled fixture")
    candidates = [dict(x1=0., y1=0., x2=10., y2=10., score=.8),
                  dict(x1=0., y1=0., x2=10., y2=10., score=.7),
                  dict(x1=20., y1=20., x2=30., y2=30., score=.6),
                  dict(x1=40., y1=40., x2=50., y2=50., score=.2)]
    require(independent_nms(candidates, .3, .3) == [candidates[0], candidates[2]], "Independent threshold/NMS fixture")
    grid = np.full((56, 56), .12); grid[0, 0] = .28; grid[-1, -1] = .93
    scores = recompute_gt_scores(grid, [[0, 0, 4, 4], [223.8, 223.8, 224, 224]], 224, 224)
    require(scores[0]["max_score"] == .28 and not scores[0]["subcell_center_fallback"], "GT-grid fixture")
    require(scores[1]["max_score"] == .93 and scores[1]["subcell_center_fallback"], "GT-subcell fixture")
    # Compare DP against independent exhaustive enumeration for small random graphs.
    import itertools
    random = np.random.default_rng(918)
    for _ in range(30):
        matrix = random.random((4, 3))
        best = (0, 0.)
        for assignment in itertools.product(range(-1, 3), repeat=4):
            selected = [j for j in assignment if j >= 0]
            if len(selected) != len(set(selected)):
                continue
            pairs = [(i, j) for i, j in enumerate(assignment) if j >= 0]
            if any(matrix[i, j] <= .5 for i, j in pairs):
                continue
            best = max(best, (len(pairs), sum(matrix[i, j] for i, j in pairs)))
        result = dp_assignment(matrix, .5)
        require(result["tp"] == best[0], "Random DP cardinality versus exhaustive fixture")
        same_number(result["best_iou_sum"], best[1], "Random DP sum versus exhaustive fixture")
    return {"status": "SCRIPT_CHECK_PASS", "actual_results_audited": False,
            "fixtures": "DP versus exhaustive30; cardinality/ties/strict threshold; empty predictions/GT; pooled/null F1; GT heatmap/subcell"}


class Auditor:
    def __init__(self):
        self.checked = {}
        self.checkpoint_rows = []
        self.image_rows = []
        self.fold_rows = []
        self.seed_rows = []
        self.heatmap_count = 0
        self.gt_score_count = 0

    def fingerprint(self, path):
        path = Path(path).resolve(strict=True)
        stamp = path.stat()
        key = str(path)
        if key in self.checked:
            require(self.checked[key]["bytes"] == stamp.st_size and self.checked[key]["mtime_ns"] == stamp.st_mtime_ns,
                    "File changed while auditing: " + key)
            return self.checked[key]
        value = {"path": key, "sha256": file_sha(path), "bytes": stamp.st_size, "mtime_ns": stamp.st_mtime_ns}
        self.checked[key] = value
        return value

    def check_entry(self, row):
        entry = self.fingerprint(row["path"])
        require(entry["sha256"] == row["sha256"], "SHA256 mismatch: " + row["path"])
        if "bytes" in row:
            require(entry["bytes"] == row["bytes"], "Byte size mismatch: " + row["path"])
        return entry

    def bound(self, path, key="payload_sha256"):
        self.fingerprint(path)
        value = read_json(path)
        require(value.get(key) == digest(value["payload"]), "Binding payload digest: " + str(path))
        return value["payload"]

    def receipt(self, path, required):
        receipt = read_json(path)
        self.fingerprint(path)
        require(receipt.get("status") == "PASS", "Engineering receipt not PASS")
        files = receipt.get("files", [])
        recorded = [str(Path(row["path"]).resolve()) for row in files]
        require(len(recorded) == len(set(recorded)), "Duplicate receipt entries")
        require({str(p.resolve()) for p in required} <= set(recorded), "Incomplete current receipt coverage")
        for row in files:
            self.check_entry(row)

    def validate_inputs(self, payload):
        require(payload["project_root"] == str(ROOT), "Binding root differs")
        require(payload.get("preprocess") == PREPROCESS, "Bound preprocessing differs")
        cv = read_json(ROOT / "protocol_cv.json")
        base = read_json(ROOT / "protocol.json")
        manifest = read_json(ROOT / "data/legacy39.json")
        authorization = REDACTED_VALUE(ROOT / "review/legacy39_authorization.json")
        require(payload["protocol"] == cv and cv["base_protocol"] == base, "Frozen protocols differ")
        require(cv["folds"] == 3 and cv["seeds"] == list(SEEDS) and cv["max_optimizer_updates"] == 10800,
                "CV budget/seeds/folds differ")
        require(cv["training"] == {"steps": 600, "checkpoint_every": 300}, "CV step budget differs")
        require(authorization.get("authorized") is True and authorization.get("scope") == "legacy39_date_grouped_cross_validation"
                and authorization.get("originals_modified") is False, "Explicit original-preserving authorization missing")
        require(isinstance(authorization.get("human_user_instruction"), str)
                and authorization["human_user_instruction"].strip() and "???" not in authorization["human_user_instruction"],
                "Authorization instruction not readable")
        require(base["inference"] == {"score_threshold": .3, "nms_iou": .3, "iou_threshold": .5,
                                     "matching": "maximum one-to-one cardinality then IoU; strict IoU>0.5"}, "Fixed inference changed")
        require(tuple(a["name"] for a in base["arms"]) == ARMS, "Fixed source arm order differs")
        for arm in base["arms"]:
            require(arm["sha256"] == SOURCE_SHA[arm["name"]], "Different pretrained source")
            require(self.fingerprint(arm["checkpoint"])["sha256"] == arm["sha256"], "Source checkpoint changed")
        required = set((ROOT / "code").rglob("*.py")) | set((ROOT / "snapshots").rglob("*.py"))
        required |= {ROOT / name for name in ("protocol.json", "protocol_cv.json", "data/legacy39.json",
                                             "review/legacy39_authorization.json", "source_binding.json")}
        self.receipt(ROOT / "review/engine_acceptance.json", required)
        self.receipt(ROOT / "review/cv_acceptance.json", required)
        root_entries = {str(Path(row["path"]).resolve()) for row in payload["files"]}
        require(len(root_entries) == len(payload["files"]), "Duplicate CV binding dependencies")
        require({str(p.resolve()) for p in required | {ROOT / "review/engine_acceptance.json", ROOT / "review/cv_acceptance.json"}}
                <= root_entries, "CV binding dependency coverage incomplete")
        for row in payload["files"] + payload["source_files"]:
            self.check_entry(row)
        source = read_json(ROOT / "source_binding.json")
        require(self.fingerprint(ROOT / "source_binding.json")["sha256"] == payload["source_binding_sha256"], "Source binding changed")
        require({(row["path"], row["sha256"]) for row in source["files"]}
                == {(row["path"], row["sha256"]) for row in payload["source_files"]}, "Frozen source file set differs")
        historical_path = [Path(row["path"]) for row in source["files"] if Path(row["path"]).name == "diagnostic_manifest.json"]
        require(len(historical_path) == 1, "Historical diagnostic source ambiguous")
        historical = read_json(historical_path[0])["groups"]["positive"]
        previous = {row["sha256"]: row for row in historical}
        records = manifest["records"]
        require(len(records) == 39 and len(previous) == 39 and sum(len(r["boxes"]) for r in records) == 45,
                "Expected exactly historical39 images and45 boxes")
        require(digest(records) == payload["records_sha256"], "Record digest differs")
        require(len({r["id"] for r in records}) == 39 and {r["sha256"] for r in records} == set(previous), "Image ID/hash coverage differs")
        require(len({r["group_id"] for r in records}) == 28, "Expected28 temporal groups")
        expected_inputs = {r["id"]: r for r in records}
        require(Counter(row["id"] for row in payload["inputs"]) == Counter(expected_inputs.keys()), "Binding inputs not exactly39")
        for entry in payload["inputs"]:
            row = expected_inputs[entry["id"]]
            require(entry["path"] == row["path"] and entry["sha256"] == row["sha256"], "Binding image identity differs")
            self.check_entry(entry)
        dates = {}
        for row in records:
            require(not {"human_confirmation", "reviewed_by", "status", "full_image_review"}.intersection(row), "Legacy labels masquerade as new review")
            require(row["annotation_source"] == ANNOTATION_SOURCE, "Legacy provenance differs")
            date = re.search(r"N(\d{8})G\d{6}", Path(row["path"]).name, re.I)
            require(date and row["date"] == date.group(1) and row["group_id"] == "DATE_" + date.group(1), "Filename date mismatch")
            require(type(row["fold"]) is int and row["fold"] in (0, 1, 2), "Invalid fold")
            require(dates.setdefault(row["date"], row["fold"]) == row["fold"], "One date crosses folds")
            old = previous[row["sha256"]]
            require(row["boxes"] == old["boxes"] and row["width"] == old["width"] and row["height"] == old["height"]
                    and Path(row["path"]).resolve() == Path(old["path"]).resolve(), "Historical label/path changed")
            with Image.open(row["path"]) as image:
                require(image.size == (row["width"], row["height"]), "Actual original dimensions differ")
            for box in row["boxes"]:
                require(len(box) == 4 and all(math.isfinite(x) for x in box)
                        and 0 <= box[0] < box[2] <= row["width"] and 0 <= box[1] < box[3] <= row["height"], "Invalid original box")
        expected_folds = []
        for fold in range(3):
            train = [r for r in records if r["fold"] != fold]
            test = [r for r in records if r["fold"] == fold]
            require(not ({r["group_id"] for r in train} & {r["group_id"] for r in test}), "Date leakage")
            require(not ({r["sha256"] for r in train} & {r["sha256"] for r in test}), "Hash leakage")
            require(sum(len(r["boxes"]) for r in test) == 15, "Fold box coverage differs")
            expected_folds.append({"fold": fold, "train_ids": [r["id"] for r in train], "test_ids": [r["id"] for r in test]})
        require(payload["fold_assignments"] == expected_folds, "Bound fold assignments differ")
        return cv, records

    def load_cpu_architecture(self, cv):
        sys.path.insert(0, str(ROOT))
        from snapshots.model import GeometryDetector
        model = GeometryDetector(Path(cv["base_protocol"]["source_assets"]), pretrained=True).cpu()
        trainable = {name for name, tensor in model.named_parameters() if tensor.requires_grad}
        encoder_names = {name for name in model.state_dict() if name.startswith("encoder.")}
        sources = {}
        for arm in cv["base_protocol"]["arms"]:
            value = torch.load(arm["checkpoint"], map_location="cpu", weights_only=False)
            model.load_state_dict(value["model"], strict=True)
            sources[arm["name"]] = {"encoder": tensor_state_hash(value["model"], encoder_names),
                                    "trainable": tensor_state_hash(value["model"], trainable)}
            del value
        return model, trainable, encoder_names, sources

    def checkpoint(self, path, arm, protocol, binding_sha, order, step, model=None):
        value = torch.load(path, map_location="cpu", weights_only=False)
        require(value.get("formal_training") is True and value.get("arm") == arm and value.get("source_sha256") == SOURCE_SHA[arm],
                "Checkpoint arm/source/formal metadata differs: " + str(path))
        require(value.get("schema_version") == 1 and value.get("sampling") ==
                "stateless SeedSequence(seed, one-based optimizer step,9173); no worker RNG", "Checkpoint schema/sampling differs")
        require(value.get("binding_sha256") == binding_sha and value.get("training") == protocol["training"], "Checkpoint input/training provenance differs")
        require(value.get("completed_optimizer_steps") == step and value.get("device") == "cuda", "Checkpoint progress/device differs")
        history = value.get("history", [])
        require(len(history) == step and [{"step": h["step"], "sample_ids": h["sample_ids"]} for h in history] == order[:step],
                "Checkpoint actual batches/progress differ")
        require(all(math.isfinite(float(row["loss"])) for row in history), "Nonfinite training history")
        require({"python", "numpy", "torch", "cuda"} <= set(value.get("rng", {})), "Incomplete RNG checkpoint")
        rng = value["rng"]
        require(isinstance(rng["python"], tuple) and len(rng["python"]) == 3
                and isinstance(rng["numpy"], tuple) and len(rng["numpy"]) == 5
                and isinstance(rng["torch"], torch.Tensor) and rng["torch"].dtype == torch.uint8
                and rng["torch"].ndim == 1 and len(rng["torch"]) > 0
                and isinstance(rng["cuda"], list) and len(rng["cuda"]) >= 1
                and all(isinstance(x, torch.Tensor) and x.dtype == torch.uint8 and x.ndim == 1 and len(x) > 0
                        for x in rng["cuda"]), "Saved RNG content is incomplete for CUDA training")
        require(value.get("scheduler") is None and value.get("amp_scaler") is None, "Unexpected scheduler/scaler")
        optimizer = value.get("optimizer", {})
        require(isinstance(optimizer.get("state"), dict) and optimizer["state"] and optimizer.get("param_groups"), "Missing AdamW state")
        for group in optimizer["param_groups"]:
            same_number(group["lr"], protocol["training"]["learning_rate"], "Saved optimizer learning rate")
            same_number(group["weight_decay"], .01, "Saved optimizer weight decay")
        for state in optimizer["state"].values():
            require({"step", "exp_avg", "exp_avg_sq"} <= set(state), "Incomplete AdamW moments")
            require(float(state["step"]) == step, "AdamW step differs from actual final progress")
            for tensor in state.values():
                require(not isinstance(tensor, torch.Tensor) or torch.isfinite(tensor).all().item(), "Nonfinite optimizer state")
        actual_hash = tensor_state_hash(value["model"])
        require(actual_hash == value.get("model_state_sha256"), "Checkpoint tensor-state digest differs")
        if model is not None:
            model.load_state_dict(value["model"], strict=True)
            require(tensor_state_hash(model.state_dict()) == actual_hash, "Independent strict CPU state reload differs")
        return value

    def evaluation_record(self, path, original, arm, source, final, binding_sha):
        row = read_json(path)
        self.fingerprint(path)
        require(row["id"] == original["id"] and row["image_sha256"] == original["sha256"]
                and Path(row["image_path"]).resolve() == Path(original["path"]).resolve(), "Evaluation image identity differs")
        require(row["width"] == original["width"] and row["height"] == original["height"]
                and row["group_id"] == original["group_id"] and row["split"] == "test", "Evaluation dimensions/group/split differs")
        require(row["arm"] == arm and row["source_sha256"] == SOURCE_SHA[arm]
                and row["final_sha256"] == final["sha256"] and row["binding_sha256"] == binding_sha, "Evaluation model provenance differs")
        require(row["ground_truth_boxes_native"] == original["boxes"], "Evaluation GT changed")
        require(row["preprocess"] == PREPROCESS, "Evaluation preprocessing differs")
        width, height = original["width"], original["height"]
        predictions = row["predictions_native"]
        candidates = row["top10_candidates_before_threshold_and_nms_native"]
        native_boxes(predictions, width, height, .3); native_boxes(candidates, width, height)
        check_predictions(row["predictions_input224"], independent_nms(row["top10_candidates_input224"], .3, .3), "Threshold/NMS recomputation")
        for native_key, input_key in (("predictions_native", "predictions_input224"),
                                      ("top10_candidates_before_threshold_and_nms_native", "top10_candidates_input224")):
            converted = []
            for p in row[input_key]:
                native_boxes([p], 224, 224)
                converted.append({"x1": p["x1"] * width / 224., "y1": p["y1"] * height / 224.,
                                  "x2": p["x2"] * width / 224., "y2": p["y2"] * height / 224., "score": p["score"]})
            check_predictions(row[native_key], converted, "Native/input224 coordinate recomputation")
        overlaps = independent_iou(predictions, original["boxes"])
        match = dp_assignment(overlaps, .5)
        for key in ("tp", "fp", "fn", "gt_count"):
            require(type(row[key]) is int and row[key] == match[key], "Independent matching count differs: " + str(path))
        same_array(np.asarray(row["iou_matrix"]).reshape(overlaps.shape), overlaps, "Prediction IoU matrix differs", atol=1e-12)
        assigned = row["matches"]
        require(len(assigned) == match["tp"], "Saved match count differs")
        used_p, used_g = set(), set()
        total = 0.
        for item in assigned:
            pi, gi = item["prediction_index"], item["gt_index"]
            require(type(pi) is int and type(gi) is int and 0 <= pi < len(predictions) and 0 <= gi < len(original["boxes"]), "Invalid match index")
            require(pi not in used_p and gi not in used_g and overlaps[pi, gi] > .5, "Duplicate/invalid saved match")
            same_number(item["iou"], float(overlaps[pi, gi]), "Saved match IoU")
            used_p.add(pi); used_g.add(gi); total += float(overlaps[pi, gi])
        same_number(total, match["best_iou_sum"], "Saved matching not maximum-IoU among maximum-cardinality assignments")
        require(row["fp_prediction_indices"] == [i for i in range(len(predictions)) if i not in used_p], "FP index complement differs")
        require(row["fn_gt_indices"] == [i for i in range(len(original["boxes"])) if i not in used_g], "FN index complement differs")
        candidate_iou = independent_iou(candidates, original["boxes"])
        same_array(np.asarray(row["candidate_iou_matrix"]).reshape(candidate_iou.shape), candidate_iou, "Candidate IoUs differ", atol=1e-12)
        heat_path = Path(row["center_heatmap"]).resolve()
        require(heat_path == Path(path).with_suffix(".center.npz").resolve(), "Unexpected heatmap path")
        self.fingerprint(heat_path)
        with np.load(heat_path, allow_pickle=False) as heat:
            require(set(heat.files) == {"center_logits", "center_probability", "original_width", "original_height", "input_size", "output_stride"}, "Heatmap key coverage differs")
            logits, probability = heat["center_logits"], heat["center_probability"]
            require(logits.shape == probability.shape == (56, 56) and np.isfinite(logits).all() and np.isfinite(probability).all(), "Nonfinite/malformed heatmap")
            require((probability >= 0).all() and (probability <= 1).all(), "Heatmap probability bounds")
            # Stable sigmoid using exp(-abs(x)); compare float64 recomputation to saved float32.
            e = np.exp(-np.abs(logits.astype(np.float64)))
            sigmoid = np.where(logits >= 0, 1. / (1. + e), e / (1. + e))
            same_array(probability, sigmoid, "Saved absolute sigmoid probability differs", atol=1.2e-7, rtol=1e-6)
            require(int(heat["original_width"]) == width and int(heat["original_height"]) == height
                    and int(heat["input_size"]) == 224 and int(heat["output_stride"]) == 4, "Heatmap coordinate metadata differs")
            gt_scores = recompute_gt_scores(probability, original["boxes"], width, height)
        require(len(row["gt_region_scores"]) == len(gt_scores), "GT score count differs")
        for gi, (actual, expected) in enumerate(zip(row["gt_region_scores"], gt_scores)):
            for key in ("max_score", "mean_score"):
                same_number(actual[key], expected[key], "GT absolute region " + key, atol=1e-10)
            require(actual["sampled_cells"] == expected["sampled_cells"]
                    and actual["subcell_center_fallback"] is expected["subcell_center_fallback"], "GT heatmap mask/fallback differs")
            maximum = float(candidate_iou[:, gi].max()) if len(candidates) else 0.
            same_number(actual["candidate_max_iou"], maximum, "Candidate best IoU per GT")
        self.heatmap_count += 1; self.gt_score_count += len(gt_scores)
        return row, {k: match[k] for k in ("tp", "fp", "fn", "gt_count")}

    def jobs(self, cv, records, root_binding_sha):
        model, trainable, encoder_names, sources = self.load_cpu_architecture(cv)
        jobs = {}
        expected_directories = set()
        for fold in range(3):
            train = [r for r in records if r["fold"] != fold]
            test = [r for r in records if r["fold"] == fold]
            for seed in SEEDS:
                directory = RUN / f"fold_{fold}" / f"seed_{seed}"
                expected_directories.add(directory.resolve())
                payload = self.bound(directory / "run_binding.json")
                binding_sha = self.fingerprint(directory / "run_binding.json")["sha256"]
                order = expected_samples(train, seed)
                require(payload["parent_binding_sha256"] == root_binding_sha and payload["fold"] == fold and payload["seed"] == seed, "Subrun binding parent/fold/seed differs")
                require(payload["train_ids"] == [r["id"] for r in train] and payload["test_ids"] == [r["id"] for r in test]
                        and payload["dev_ids"] == [] and payload["batch_order_sha256"] == digest(order), "Subrun split/sampling differs")
                protocol = payload["protocol"]
                training = copy.deepcopy(cv["base_protocol"]["training"])
                training.update(cv["training"]); training["seed"] = seed
                require(protocol["training"] == training and protocol["arms"] == cv["base_protocol"]["arms"]
                        and protocol["inference"] == cv["base_protocol"]["inference"], "Subrun config/source/threshold differs")
                lock_path = directory / "final_lock.json"
                lock = read_json(lock_path)["payload"]
                self.fingerprint(lock_path)
                require(lock["binding_sha256"] == binding_sha and lock["inference"] == protocol["inference"]
                        and lock["selection"] == "fixed final optimizer step for both arms"
                        and lock["preprocess"] == PREPROCESS, "Final lock config differs")
                require(Counter(r["arm"] for r in lock["finals"]) == Counter(ARMS), "Both and only both final arms required")
                paired = read_json(directory / "paired_batches.json")
                self.fingerprint(directory / "paired_batches.json")
                require(paired.get("binding_sha256") == binding_sha and paired.get("paired_actual_batch_order_verified") is True
                        and paired.get("steps") == 600 and paired.get("batch_order_sha256") == digest(order), "Saved paired-batch receipt differs")
                jobs[(fold, seed)] = {"directory": directory, "binding_sha": binding_sha, "rows": {}, "metrics": {}}
                for arm in ARMS:
                    checkpoint_dir = directory / "checkpoints" / arm
                    index = read_json(checkpoint_dir / "resume.json")
                    self.fingerprint(checkpoint_dir / "resume.json")
                    require([e["step"] for e in index["checkpoints"]] == [300, 600], "Expected two fixed step checkpoints")
                    require([e["file"] for e in index["checkpoints"]] == ["step_000300.pt", "step_000600.pt"], "Unexpected checkpoint selection")
                    require({p.name for p in checkpoint_dir.glob("*.pt")} == {"step_000300.pt", "step_000600.pt", "final.pt"}, "Checkpoint file set differs")
                    for entry in index["checkpoints"]:
                        self.check_entry({"path": str(checkpoint_dir / entry["file"]), "sha256": entry["sha256"]})
                    final = next(r for r in lock["finals"] if r["arm"] == arm)
                    require(Path(final["path"]).resolve() == (checkpoint_dir / "final.pt").resolve()
                            and final["source_sha256"] == SOURCE_SHA[arm] and final["completed_optimizer_steps"] == 600, "Final lock file/source/progress differs")
                    self.check_entry(final)
                    require(index["final"]["sha256"] == final["sha256"] and index["final"]["step"] == 600, "Index final differs from lock")
                    last_hash = None
                    for step in (300, 600):
                        value = self.checkpoint(checkpoint_dir / f"step_{step:06d}.pt", arm, protocol, binding_sha, order, step)
                        last_hash = value["model_state_sha256"]
                        require(tensor_state_hash(value["model"], encoder_names) == sources[arm]["encoder"], "Frozen source encoder changed")
                        del value
                    value = self.checkpoint(checkpoint_dir / "final.pt", arm, protocol, binding_sha, order, 600, model)
                    require(value["model_state_sha256"] == last_hash, "Final differs from fixed last checkpoint")
                    require(tensor_state_hash(value["model"], encoder_names) == sources[arm]["encoder"], "Final frozen encoder changed")
                    changed = tensor_state_hash(value["model"], trainable) != sources[arm]["trainable"]
                    require(changed, "Final trainable state never changed from source")
                    self.checkpoint_rows.append({"fold": fold, "seed": seed, "arm": arm, "optimizer_steps": 600,
                                                 "source_sha256": SOURCE_SHA[arm], "final_sha256": final["sha256"],
                                                 "strict_cpu_reload": True, "frozen_encoder_unchanged": True,
                                                 "trainable_changed": changed, "actual_paired_order_sha256": digest(order)})
                    del value
                    target = directory / "evaluation/test" / arm
                    completed = read_json(target / "complete.json")
                    self.fingerprint(target / "complete.json")
                    require(completed["final_lock_sha256"] == self.fingerprint(lock_path)["sha256"], "Evaluation final lock signature differs")
                    require(datetime.fromisoformat(read_json(lock_path)["locked_utc"])
                            <= datetime.fromisoformat(completed["completed_utc"]), "Evaluation receipt predates final lock")
                    expected_files = {target / "summary.json"}
                    for original in test:
                        key = hashlib.sha256(original["id"].encode()).hexdigest()[:20]
                        expected_files |= {target / (key + ".json"), target / (key + ".center.npz")}
                    require({Path(e["path"]).resolve() for e in completed["files"]} == {p.resolve() for p in expected_files}
                            and len(completed["files"]) == len(expected_files), "Evaluation complete coverage differs")
                    for entry in completed["files"]:
                        self.check_entry(entry)
                    require({p.resolve() for p in target.iterdir() if p.is_file()} == {p.resolve() for p in expected_files | {target / "complete.json"}},
                            "Unexpected/missing evaluation files")
                    rows, metrics = [], []
                    for original in test:
                        key = hashlib.sha256(original["id"].encode()).hexdigest()[:20]
                        row, match = self.evaluation_record(target / (key + ".json"), original, arm, sources[arm], final, binding_sha)
                        rows.append(row); metrics.append(match)
                        self.image_rows.append({"seed": seed, "arm": arm, "fold": fold, "id": original["id"], **match})
                    expected_metrics = pooled(metrics)
                    summary = read_json(target / "summary.json")
                    require(summary["split"] == "test" and summary["arm"] == arm and summary["image_count"] == len(test)
                            and summary["source_sha256"] == SOURCE_SHA[arm] and summary["final_sha256"] == final["sha256"]
                            and summary["binding_sha256"] == binding_sha and summary["thresholds"] == protocol["inference"], "Evaluation summary provenance differs")
                    check_metrics(summary["metrics"], expected_metrics, "Fold evaluation summary")
                    check_metrics(summary["negative_images"], pooled([]), "No-negative summary")
                    require(summary["real_curve_loss_implemented"] is False and summary["no_threshold_or_checkpoint_selection"] is True, "Evaluation selection/curve disclosure differs")
                    self.fold_rows.append({"fold": fold, "seed": seed, "arm": arm, "images": len(test), **expected_metrics})
                    jobs[(fold, seed)]["rows"][arm] = rows
                    jobs[(fold, seed)]["metrics"][arm] = expected_metrics
                print(json.dumps({"audit_progress": "job_verified", "fold": fold, "seed": seed, "device": "cpu"}), flush=True)
        actual_directories = {p.resolve() for p in RUN.glob("fold_*/seed_*") if p.is_dir()}
        require(actual_directories == expected_directories, "Unexpected/missing fold/seed directories")
        require(not [p for p in RUN.rglob("*") if p.is_file() and "best" in p.name.casefold()], "A best-selection artifact exists")
        del model
        return jobs

    def csv_rows(self, path):
        self.fingerprint(path)
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if Path(path).name == "oof_source.csv":
                expected = ["seed", "arm", "fold", "id", "date", "group_id", "image_sha256", "tp", "fp", "fn", "gt_count",
                            "native_boxes", "native_predictions", "center_heatmap", "final_sha256", "annotation_source", "scope"]
            elif Path(path).name == "seed_metrics.csv":
                expected = ["seed", "arm", "images", "tp", "fp", "fn", "gt_count", "precision", "recall", "f1"]
            else:
                expected = ["seed", "arm", "fold", "images", "tp", "fp", "fn", "gt_count", "precision", "recall", "f1"]
            require(reader.fieldnames == expected, "CSV column coverage differs: " + str(path))
            return list(reader)

    def aggregate(self, records, jobs, root_binding_sha):
        summary = read_json(RUN / "summary.json")
        self.fingerprint(RUN / "summary.json")
        require(summary["status"] == "complete" and summary["binding_sha256"] == root_binding_sha
                and summary["oof_images_per_seed_arm"] == 39 and summary["boxes_per_seed_arm"] == 45
                and summary["seeds"] == list(SEEDS), "Top summary metadata differs")
        original_by_id = {r["id"]: r for r in records}
        oof_map = {}
        for seed in SEEDS:
            for arm in ARMS:
                path = RUN / f"oof_seed_{seed}_{arm}.json"
                result = read_json(path); self.fingerprint(path)
                require(result["binding_sha256"] == root_binding_sha, "OOF parent binding differs")
                rows = result["records"]
                require(len(rows) == 39 and Counter(r["id"] for r in rows) == Counter(original_by_id.keys()), "OOF image not exactly once")
                matches = []
                for row in rows:
                    original = original_by_id[row["id"]]
                    fold = original["fold"]
                    expected = next(r for r in jobs[(fold, seed)]["rows"][arm] if r["id"] == row["id"])
                    for key, value in expected.items():
                        require(row.get(key) == value, "OOF did not preserve actual archived evaluation: " + key)
                    require(row["cv_seed"] == seed and row["held_out_fold"] == fold and row["date"] == original["date"]
                            and row["annotation_source"] == ANNOTATION_SOURCE and row["new_human_review"] is False
                            and row["historically_seen_by_workflow"] is True, "OOF heldout/provenance disclosure differs")
                    match = dp_assignment(independent_iou(row["predictions_native"], original["boxes"]), .5)
                    matches.append(match)
                    oof_map[(seed, arm, row["id"])] = row
                metrics = pooled(matches)
                check_metrics(result["metrics"], metrics, "OOF metrics")
                self.seed_rows.append({"seed": seed, "arm": arm, "images": 39, **metrics})
        require(len(oof_map) == 234 and len(self.checkpoint_rows) == 18 and len(self.fold_rows) == 18, "Run/OOF coverage differs")
        for field, expected, keys in (("seed_metrics", self.seed_rows, ("seed", "arm")),
                                      ("per_fold", self.fold_rows, ("seed", "arm", "fold"))):
            actual = summary[field]
            amap = {tuple(row[k] for k in keys): row for row in actual}
            require(len(actual) == len(expected) == len(amap), "Summary duplicate/missing metrics rows")
            for row in expected:
                saved = amap[tuple(row[k] for k in keys)]
                require(saved["images"] == row["images"], "Summary image count differs")
                check_metrics(saved, row, "Independent top " + field)
        stats = {}
        for arm in ARMS:
            group = [r for r in self.seed_rows if r["arm"] == arm]
            stats[arm] = {}
            for key in ("precision", "recall", "f1"):
                values = [r[key] for r in group]
                if all(v is not None for v in values):
                    stats[arm][key] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
                    for measure, value in stats[arm][key].items():
                        same_number(summary["three_seed_mean_and_sample_sd"][arm][key][measure], value, "Three-seed summary " + measure)
        differences = []
        require(len(summary["paired_seed_differences_exploratory"]) == 3, "Paired difference coverage differs")
        for seed in SEEDS:
            values = {r["arm"]: r["f1"] for r in self.seed_rows if r["seed"] == seed}
            difference = values["geometry_pretrained"] - values["box_pretrained"]
            reported = [r for r in summary["paired_seed_differences_exploratory"] if r["seed"] == seed]
            require(len(reported) == 1, "Paired difference seed missing/duplicate")
            same_number(reported[0]["geometry_minus_box_pooled_f1"], difference, "Paired geometry-minus-box F1")
            differences.append({"seed": seed, "geometry_minus_box_pooled_f1": difference})
        for name, expected, keys in (("seed_metrics.csv", self.seed_rows, ("seed", "arm")),
                                      ("fold_metrics.csv", self.fold_rows, ("seed", "arm", "fold"))):
            rows = self.csv_rows(RUN / name)
            lookup = {tuple(str(r[k]) for k in keys): r for r in rows}
            require(len(rows) == len(expected) == len(lookup), "CSV metric row coverage differs: " + name)
            for row in expected:
                saved = lookup[tuple(str(row[k]) for k in keys)]
                for key in ("images", "tp", "fp", "fn", "gt_count"):
                    require(int(saved[key]) == row[key], "CSV count differs: " + name)
                for key in ("precision", "recall", "f1"):
                    same_number(None if saved[key] == "" else float(saved[key]), row[key], "CSV metric differs: " + name)
        source_csv = self.csv_rows(RUN / "oof_source.csv")
        require(len(source_csv) == 234, "OOF source CSV must have234 data rows")
        seen = set()
        for saved in source_csv:
            key = (int(saved["seed"]), saved["arm"], saved["id"])
            require(key in oof_map and key not in seen, "OOF CSV duplicate/unknown image")
            seen.add(key)
            row = oof_map[key]
            for field, source in (("fold", "held_out_fold"), ("tp", "tp"), ("fp", "fp"), ("fn", "fn"), ("gt_count", "gt_count")):
                require(int(saved[field]) == row[source], "OOF CSV integer field differs")
            for field, source in (("date", "date"), ("group_id", "group_id"), ("image_sha256", "image_sha256"),
                                   ("center_heatmap", "center_heatmap"), ("final_sha256", "final_sha256"), ("annotation_source", "annotation_source")):
                require(saved[field] == row[source], "OOF CSV source field differs")
            require(json.loads(saved["native_boxes"]) == row["ground_truth_boxes_native"]
                    and json.loads(saved["native_predictions"]) == row["predictions_native"], "OOF CSV native data differs")
            require(saved["scope"] == "legacy39_date_grouped_cross_validation", "OOF CSV scope differs")
        artifacts = {str(Path(e["path"]).resolve()) for e in summary["artifacts"]}
        expected_artifacts = {str((RUN / f"oof_seed_{seed}_{arm}.json").resolve()) for seed in SEEDS for arm in ARMS}
        expected_artifacts |= {str((RUN / name).resolve()) for name in ("oof_source.csv", "seed_metrics.csv", "fold_metrics.csv")}
        require(artifacts == expected_artifacts and len(summary["artifacts"]) == 9, "Summary artifact coverage differs")
        for entry in summary["artifacts"]:
            self.check_entry(entry)
        return {"seed_metrics_recomputed": self.seed_rows, "fold_metrics_recomputed": self.fold_rows,
                "three_seed_mean_and_sample_sd_recomputed": stats, "paired_seed_differences_recomputed": differences,
                "interpretation": "Geometry benefit is assessed only by paired geometry-minus-box OOF differences under identical fine-tuning. "
                                  "These results do not separately identify the benefit of fine-tuning itself; old zero-shot historical scores are not a fair same-task baseline."}

    def run(self):
        initial_status = read_json(RUN / "status.json")
        require(initial_status.get("state") == "complete", "Full audit requires completed CV status")
        status_signature = self.fingerprint(RUN / "status.json")["sha256"]
        require(initial_status.get("completed_optimizer_updates") == 10800
                and initial_status.get("planned_optimizer_updates") == 10800, "Total optimizer budget incomplete")
        payload = self.bound(RUN / "binding.json")
        root_binding_sha = self.fingerprint(RUN / "binding.json")["sha256"]
        require(initial_status["binding_sha256"] == root_binding_sha, "Status binding differs")
        cv, records = self.validate_inputs(payload)
        jobs = self.jobs(cv, records, root_binding_sha)
        metrics = self.aggregate(records, jobs, root_binding_sha)
        require(initial_status["metrics"] == read_json(RUN / "summary.json")["three_seed_mean_and_sample_sd"],
                "Completed status metrics differ from signed summary")
        self.check_entry(initial_status["summary"])
        require(Path(initial_status["summary"]["path"]).resolve() == (RUN / "summary.json").resolve(), "Status summary path differs")
        require(self.heatmap_count == 234 and self.gt_score_count == 270, "Heatmap/GT score audit coverage differs")
        require(file_sha(RUN / "status.json") == status_signature, "Status changed during audit")
        for entry in self.checked.values():
            stamp = Path(entry["path"]).stat()
            require(stamp.st_size == entry["bytes"] and stamp.st_mtime_ns == entry["mtime_ns"], "Audited artifact changed during audit")
        return {"status": "PASS", "scope": SCOPE, "audited_utc": datetime.now(timezone.utc).isoformat(),
                "audit_script": {"path": str(Path(__file__).resolve()), "sha256": file_sha(__file__)},
                "actual_results_audited": True, "training_performed_by_audit": False, "audit_device": "cpu",
                "run_binding_sha256": root_binding_sha, "coverage": {"completed_arm_runs": 18, "optimizer_updates_per_run": 600,
                    "optimizer_updates_total": 10800, "original_images": 39, "original_boxes": 45, "date_groups": 28,
                    "oof_seed_arm_sets": 6, "oof_rows": 234, "fold_metrics_rows": 18, "heatmaps_checked": 234,
                    "gt_regions_recomputed": 270, "strict_final_cpu_reloads": 18},
                "independent_matching": "GT-bitmask dynamic programming; maximum valid cardinality then summed IoU; strict IoU>0.5. Engine matcher never called.",
                "checkpoints": self.checkpoint_rows, **metrics,
                "checked_files": list(self.checked.values()),
                "limitations": [SCOPE, "Existing provided labels were checked unchanged, not newly reviewed for domain correctness.",
                    "All images are historically positive; no verified negative-image false-alarm estimate.",
                    "No model forward inference or retraining was repeated. Archived prediction/heatmap consistency, strict CPU state reload, provenance and independent metrics were checked.",
                    "Seed SD measures fine-tuning variation from shared fixed source weights, not independent event uncertainty."]}


def write_result(value):
    require(OUTPUT.resolve().is_relative_to((ROOT / "review").resolve()), "Audit output escapes review directory")
    temporary = OUTPUT.with_name(OUTPUT.name + ".tmp-" + str(os.getpid()))
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, OUTPUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-script", action="store_true", help="Synthetic algorithm fixtures only; no actual CV audit or report write")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.check_script:
        print(json.dumps(fixtures()), flush=True)
        return 0
    if not (RUN / "status.json").is_file() or read_json(RUN / "status.json").get("state") != "complete":
        print(json.dumps({"status": "NOT_READY", "actual_results_audited": False,
                          "reason": "Training status is not complete; no result-audit receipt was written."}), flush=True)
        return 2
    try:
        fixtures()
        result = Auditor().run()
        write_result(result)
        print(json.dumps({"status": "PASS", "output": str(OUTPUT), "coverage": result["coverage"],
                          "seed_metrics_recomputed": result["seed_metrics_recomputed"]}), flush=True)
        return 0
    except Exception as exc:
        failure = {"status": "FAIL", "scope": SCOPE, "actual_results_audited": True,
                   "audit_completed": False, "training_performed_by_audit": False,
                   "audited_utc": datetime.now(timezone.utc).isoformat(), "error_type": type(exc).__name__,
                   "error": str(exc), "traceback": traceback.format_exc(),
                   "audit_script": {"path": str(Path(__file__).resolve()), "sha256": file_sha(__file__)}}
        write_result(failure)
        print(json.dumps(failure, ensure_ascii=False), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
