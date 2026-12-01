"""Traceable box-level evaluation for the transfer pilot.

Coordinates are continuous xyxy (no +1). An edge is matchable only when IoU
is STRICTLY greater than the registered threshold. Matching maximizes the
number of true positives first, then the sum of their IoUs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment


def _box(value: Any, name: str) -> list[float]:
    if isinstance(value, dict):
        value = [value[k] for k in ("x1", "y1", "x2", "y2")]
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 4:
        raise ValueError(f"{name}: expected four xyxy coordinates")
    result = [float(v) for v in value]
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f"{name}: nonfinite coordinate")
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError(f"{name}: zero or negative area")
    return result


def box_iou_matrix(predictions: list, targets: list) -> np.ndarray:
    p = np.asarray([_box(v, "prediction") for v in predictions], dtype=np.float64).reshape(-1, 4)
    g = np.asarray([_box(v, "target") for v in targets], dtype=np.float64).reshape(-1, 4)
    if not len(p) or not len(g):
        return np.zeros((len(p), len(g)), dtype=np.float64)
    lo = np.maximum(p[:, None, :2], g[None, :, :2])
    hi = np.minimum(p[:, None, 2:], g[None, :, 2:])
    wh = np.maximum(hi - lo, 0.0)
    intersection = wh[..., 0] * wh[..., 1]
    p_area = np.prod(p[:, 2:] - p[:, :2], axis=1)
    g_area = np.prod(g[:, 2:] - g[:, :2], axis=1)
    return intersection / (p_area[:, None] + g_area[None, :] - intersection)


def _maximal_matching(iou: np.ndarray, threshold: float) -> list[dict]:
    if iou.ndim != 2 or not np.isfinite(iou).all():
        raise ValueError("IoU matrix must be finite and two-dimensional")
    if not iou.size:
        return []
    eligible = iou > threshold
    # Any possible change in summed IoU is <= min(n_pred, n_gt). Thus this
    # bonus makes one extra eligible edge preferable to any IoU trade-off.
    cardinality_bonus = min(iou.shape) + 1.0
    reward = np.where(eligible, cardinality_bonus + iou, 0.0)
    rows, cols = linear_sum_assignment(-reward)
    return [
        {"prediction_index": int(i), "gt_index": int(j), "iou": float(iou[i, j])}
        for i, j in zip(rows, cols) if eligible[i, j]
    ]


def _metrics(tp: int, fp: int, fn: int) -> dict:
    n_gt = tp + fn
    n_predictions = tp + fp
    return {
        "TP": int(tp), "FP": int(fp), "FN": int(fn),
        "n_gt": int(n_gt), "n_predictions": int(n_predictions),
        "precision": float(tp / n_predictions) if n_predictions else 0.0,
        "recall": float(tp / n_gt) if n_gt else None,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if n_gt else None,
    }


def eval_predictions(
    predictions: list[list[dict]], gt_boxes: list[list[list[float]]],
    iou_threshold: float = 0.5,
) -> dict:
    """Pool box TP/FP/FN over images; do not average image-level F1 values.

    This low-level interface requires explicit ground truth for every image.
    Use evaluate_model for records that may contain unannotated images.
    Negative-only / empty collections have undefined recall and F1 (null).
    """
    if not math.isfinite(iou_threshold) or not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be finite and in [0, 1]")
    if len(predictions) != len(gt_boxes):
        raise ValueError("predictions and gt_boxes must have equal image counts")
    tp = fp = fn = 0
    per_image = []
    for image_index, (pred, gt) in enumerate(zip(predictions, gt_boxes)):
        if gt is None:
            raise ValueError("Missing boxes are unannotated, not negative ground truth")
        pred = list(pred)
        gt = list(gt)
        for entry in pred:
            if "score" in entry:
                score = float(entry["score"])
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Prediction score must be an absolute probability in [0, 1]")
        matches = _maximal_matching(box_iou_matrix(pred, gt), iou_threshold)
        one = _metrics(len(matches), len(pred) - len(matches), len(gt) - len(matches))
        one.update({"image_index": image_index, "matches": matches})
        per_image.append(one)
        tp += one["TP"]
        fp += one["FP"]
        fn += one["FN"]
    result = _metrics(tp, fp, fn)
    result.update({
        "image_count": len(predictions), "iou_threshold": float(iou_threshold),
        "iou_comparison": ">", "coordinate_convention": "continuous_xyxy_no_plus_one",
        "matching": "maximum_cardinality_then_maximum_total_iou",
        "aggregation": "pooled_box_counts", "per_image": per_image,
    })
    return result


def _record_ground_truth(record: dict) -> tuple[list | None, str]:
    negative = record.get("negative_group")
    if negative is not None and negative is not False and not isinstance(negative, (str, bool)):
        raise ValueError("negative_group must be a boolean or a descriptive group string")
    explicit_negative = bool(negative)
    boxes = record.get("boxes")
    if boxes is None or len(boxes) == 0:
        if explicit_negative:
            return [], "explicit_negative_group"
        return None, "unannotated_no_spatial_ground_truth"
    if explicit_negative:
        raise ValueError("A negative_group record cannot also have positive boxes")
    return [_box(v, "record target") for v in boxes], "positive_boxes"


def evaluate_model(
    model: Any, records: list[dict], device: Any, batch_size: int = 4,
    size: int = 224, score_threshold: float = 0.3, *, iou_threshold: float = 0.5,
    topk: int = 10, nms_iou: float = 0.3, decoder: Callable | None = None,
) -> dict:
    """Infer fixed-threshold boxes and restore coordinates to native pixels.

    Boxes missing/None/[] are not treated as negatives without an explicit
    ``negative_group`` marker. Such images retain predictions and provenance,
    but are excluded from all localization metrics. Input hashes, if supplied,
    are checked before inference. No per-image or per-map normalization occurs.
    ``decoder`` is injectable for CPU checks; production uses model.decode_detections.
    """
    import torch
    if decoder is None:
        try:
            from .model import decode_detections
        except ImportError:
            from model import decode_detections
        decoder = decode_detections
    if batch_size < 1 or size < 1 or topk < 1:
        raise ValueError("batch_size, size and topk must be positive")
    if not 0 <= score_threshold <= 1 or not math.isfinite(score_threshold):
        raise ValueError("score_threshold must be finite and in [0, 1]")
    if not 0 <= iou_threshold <= 1 or not math.isfinite(iou_threshold):
        raise ValueError("iou_threshold must be finite and in [0, 1]")
    if not 0 <= nms_iou <= 1 or not math.isfinite(nms_iou):
        raise ValueError("nms_iou must be finite and in [0, 1]")
    entries: list[dict] = []
    was_training = bool(model.training)
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(records), batch_size):
                batch = records[start:start + batch_size]
                tensors, metadata = [], []
                for offset, record in enumerate(batch):
                    # Windows sandbox may deny GetFinalPathNameByHandle used by
                    # strict resolve even though ordinary file reads are allowed.
                    # Use an absolute lexical path, then open and hash its bytes.
                    path = Path(record["path"]).absolute()
                    raw = path.read_bytes()
                    digest = hashlib.sha256(raw).hexdigest()
                    if record.get("sha256") and digest.lower() != str(record["sha256"]).lower():
                        raise ValueError(f"Input SHA256 mismatch: {path}")
                    if record.get("bytes") is not None and len(raw) != int(record["bytes"]):
                        raise ValueError(f"Input byte count mismatch: {path}")
                    with Image.open(io.BytesIO(raw)) as image:
                        width, height = image.size
                        for key, actual in (("width", width), ("height", height)):
                            if record.get(key) is not None and int(record[key]) != actual:
                                raise ValueError(f"Input {key} mismatch: {path}")
                        image = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                        array = np.asarray(image, dtype=np.float32).copy() / 255.0
                    target, annotation_kind = _record_ground_truth(record)
                    if target is not None:
                        for box in target:
                            if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                                raise ValueError(f"Target outside native image: {path}")
                    tensors.append(torch.from_numpy(array).permute(2, 0, 1))
                    metadata.append({
                        "image_index": start + offset, "id": record.get("id", path.stem),
                        "path": str(path), "sha256": digest, "bytes": len(raw),
                        "width": width, "height": height, "boxes": target,
                        "negative_group": record.get("negative_group"),
                        "annotation_kind": annotation_kind, "group": record.get("group"),
                    })
                outputs = model(torch.stack(tensors).to(device))
                decoded = decoder(outputs, size=size, score_threshold=score_threshold, topk=topk, nms_iou=nms_iou)
                if len(decoded) != len(batch):
                    raise ValueError("Decoder output image count differs from batch size")
                for item, predictions in zip(metadata, decoded):
                    native = []
                    for entry in predictions:
                        box = _box(entry, "decoded prediction")
                        score = float(entry["score"])
                        if not math.isfinite(score) or not 0 <= score <= 1:
                            raise ValueError("Decoded score must be finite and in [0,1]")
                        if score < score_threshold:
                            raise ValueError("Decoder returned prediction below the fixed threshold")
                        if box[0] < 0 or box[1] < 0 or box[2] > size or box[3] > size:
                            raise ValueError("Decoder must clip predictions to input image bounds")
                        sx, sy = item["width"] / size, item["height"] / size
                        native.append(dict(zip(("x1", "y1", "x2", "y2"), [box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy]), score=score))
                    item["predictions"] = native
                    item["evaluated"] = item["boxes"] is not None
                    if item["evaluated"]:
                        one = eval_predictions([native], [item["boxes"]], iou_threshold)
                        item["metrics"] = one["per_image"][0]
                    else:
                        item["metrics"] = None
                    entries.append(item)
    finally:
        model.train(was_training)
    labeled = [v for v in entries if v["evaluated"]]
    aggregate = eval_predictions([v["predictions"] for v in labeled], [v["boxes"] for v in labeled], iou_threshold)
    aggregate.pop("per_image")
    negative = [v for v in labeled if v["annotation_kind"] == "explicit_negative_group"]
    aggregate.update({
        "input_image_count": len(entries), "evaluated_image_count": len(labeled),
        "unannotated_image_count": len(entries) - len(labeled),
        "positive_image_count": len(labeled) - len(negative), "negative_image_count": len(negative),
        "false_positives_per_negative_image": (
            float(sum(len(v["predictions"]) for v in negative) / len(negative)) if negative else None
        ),
    })
    return {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {"input_size": size, "input": "RGB_float32_0_to_1", "resize": "PIL_BILINEAR_stretch",
                     "score_threshold": score_threshold, "score_kind": "absolute_sigmoid_no_minmax",
                     "topk": topk, "nms_iou": nms_iou, "iou_threshold": iou_threshold,
                     "iou_comparison": ">", "negative_requires_explicit_group": True},
        "aggregate": aggregate, "per_image": entries,
    }


def _self_test(root: Path) -> dict:
    import tempfile
    import torch
    checks = []
    def check(name: str, condition: bool, observed: Any = None):
        checks.append({"name": name, "passed": bool(condition), "observed": observed})
        if not condition:
            raise AssertionError(name)
    def p(box, score=.8):
        return dict(zip(("x1", "y1", "x2", "y2"), box), score=score)
    one = eval_predictions([[p([0, 0, 2, 1])]], [[[0, 0, 1, 1]]])
    check("strict_iou_exactly_half_is_not_match", (one["TP"], one["FP"], one["FN"]) == (0, 1, 1), one)
    one = eval_predictions([[p([0, 0, 1, 1]), p([0, 0, 1, 1])]], [[[0, 0, 1, 1]]])
    check("one_gt_two_predictions_one_to_one", (one["TP"], one["FP"], one["FN"]) == (1, 1, 0))
    one = eval_predictions([[]], [[[0, 0, 1, 1]]])
    check("missing_prediction_is_fn", one["f1"] == 0 and one["FN"] == 1)
    one = eval_predictions([[p([0, 0, 1, 1])]], [[]])
    check("negative_only_recall_f1_null", one["FP"] == 1 and one["recall"] is None and one["f1"] is None)
    one = eval_predictions([], [])
    check("empty_collection_is_not_perfect", one["f1"] is None and one["image_count"] == 0)
    matches = _maximal_matching(np.asarray([[.9, .6], [.55, 0.0]]), .5)
    check("cardinality_precedes_total_iou", len(matches) == 2 and sum(v["iou"] for v in matches) == 1.15, matches)
    matches = _maximal_matching(np.asarray([[.9, .6], [.7, .8]]), .5)
    check("iou_is_secondary_objective", [(v["prediction_index"], v["gt_index"]) for v in matches] == [(0, 0), (1, 1)], matches)
    one = eval_predictions([[p([0, 0, 1, 1])], []], [[[0, 0, 1, 1]], [[0, 0, 1, 1]]])
    check("counts_pooled_before_f1", math.isclose(one["f1"], 2/3))
    try:
        eval_predictions([[p([0, 0, float("nan"), 1])]], [[]])
    except ValueError:
        rejected = True
    else:
        rejected = False
    check("nonfinite_prediction_rejected", rejected)
    check("missing_boxes_not_negative", _record_ground_truth({"boxes": None})[0] is None)
    check("empty_boxes_without_negative_marker_not_negative", _record_ground_truth({"boxes": []})[0] is None)
    check("explicit_negative_marker_accepted", _record_ground_truth({"boxes": None, "negative_group": "diagnostic_negative"})[0] == [])
    class Dummy(torch.nn.Module):
        def forward(self, images):
            check("input_rgb_unit_range", images.shape[1:] == (3, 224, 224) and images.min() >= 0 and images.max() <= 1)
            return len(images)
    def decoder(n, **kwargs):
        return [[p([56, 56, 168, 168])]] * n
    with tempfile.TemporaryDirectory(dir=root / "checks") as tmp:
        path = Path(tmp) / "non_square.png"
        Image.new("RGB", (400, 200), (20, 40, 60)).save(path)
        model = Dummy().train()
        records = [{"path": str(path), "boxes": [[100, 50, 300, 150]]},
                   {"path": str(path), "boxes": None},
                   {"path": str(path), "boxes": None, "negative_group": "synthetic_test"}]
        result = evaluate_model(model, records, "cpu", decoder=decoder)
        check("native_coordinates_restored_non_square", result["per_image"][0]["predictions"][0]["x1"] == 100 and result["per_image"][0]["predictions"][0]["y2"] == 150)
        check("unannotated_excluded_from_aggregate", result["aggregate"]["evaluated_image_count"] == 2 and result["aggregate"]["unannotated_image_count"] == 1)
        check("model_training_state_restored", model.training)
        check("native_sha_recorded", result["per_image"][0]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest())
        try:
            evaluate_model(model, [{"path": str(path), "sha256": "0"*64}], "cpu", decoder=decoder)
        except ValueError:
            rejected = True
        else:
            rejected = False
        check("input_hash_mismatch_rejected", rejected)
        class FixedDense(torch.nn.Module):
            def forward(self, images):
                n = len(images)
                logits = torch.full((n, 1, 56, 56), -8.)
                logits[:, :, 28, 28] = 2.
                return {"center_logits": logits, "wh": torch.full((n, 2, 56, 56), 112.),
                        "offset": torch.zeros((n, 2, 56, 56))}
        integrated = evaluate_model(FixedDense(), records[:1], "cpu")
        check("real_dense_decoder_native_round_trip", integrated["aggregate"]["TP"] == 1 and integrated["aggregate"]["FP"] == 0 and integrated["aggregate"]["FN"] == 0)
        expected_score = float(torch.tensor(2.).sigmoid())
        check("real_dense_decoder_absolute_sigmoid", integrated["per_image"][0]["predictions"][0]["score"] == expected_score)
    return {"status": "PASS", "created_utc": datetime.now(timezone.utc).isoformat(),
            "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "checks": checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("Use --self-test, or import evaluate_model / eval_predictions")
    experiment_root = Path(__file__).resolve().parents[1]
    (experiment_root / "checks").mkdir(exist_ok=True)
    result = _self_test(experiment_root)
    target = experiment_root / "checks" / "evaluation_test.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "check_count": len(result["checks"]), "output": str(target)}, ensure_ascii=False))
