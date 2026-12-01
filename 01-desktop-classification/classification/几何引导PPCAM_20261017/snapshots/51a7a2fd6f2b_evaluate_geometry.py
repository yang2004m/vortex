"""Read-only fixed-protocol evaluation of the paired geometry PPCAM pilot.

The 39 spatially annotated images are a local diagnostic, never a selection set.
All writes are confined to the supplied new experiment directory. Importing this
module does not initialize torch/CUDA, load a checkpoint, or run inference.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np

# Must precede the first torch/CUDA import for a standalone deterministic CLI.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

MAP_ORDER = ("M0_SAF_only", "M1_SA_x_SAF", "M2_PSA_only", "M3_PSA_x_SAF")
PRIMARY_NAMES = ("source", "baseline_final", "geometry_final")
IMAGE_SIZE = 440
PROTOCOL = dict(class_index=1, normalization="per-image per-map minmax after bilinear resize",
                heatmap_threshold=0.2, threshold_comparison=">=", connectivity=8,
                minimum_component_area=1, iou_threshold=0.5, iou_comparison=">",
                box_coordinates="continuous xyxy-exclusive; no +1",
                matching="max-cardinality, then max-total-IoU, then deterministic tie",
                primary="fixed vortex class 1, no classification gate",
                secondary="same fixed-class map, predictions emptied when predicted class != 1")
MAP_SOURCE_SHA = "960a293f97fd6f5f6269d2534a7fef61249e433ad2cacbf434a7e75f860eaed5"
MATCHER_SOURCE_SHA = "60d13fcb274361e9e0a4d25d12a272d31f9bfb85963f27d88928e8cc2407bd9b"
GT_SOURCE_SHA = "35a68ba6b0d642d869a579427247672412d5c7fcef71abe4ca7a9a1ccaa842c4"
NEGATIVE_MANIFEST_SHA = "719fd6517d5a77867d3b9e8a0e67cad9886300d6c32ec2cd3c1e4c826c2cfd85"
HISTORICAL_LOC_CONFIG_SHA = "ac914ffb0ee5b6ffbfa9bfcac9a6ae4d1044b57208001bdec2f2c73e4d28d8f1"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Refusing an empty result table")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                             if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})
    temporary.replace(path)


def freeze(path, value):
    value = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    if Path(path).exists():
        if read_json(path) != value:
            raise RuntimeError("Evaluation identity changed; preserve prior output: " + str(path))
    else:
        write_json(path, value)


def assert_inside(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError("Output must stay in the new experiment directory")
    return path


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_legacy(project):
    code = Path(project) / "补充实验_任务1_2_4_5" / "code"
    source = code / "map_evaluation.py"
    if sha(source) != MAP_SOURCE_SHA:
        raise RuntimeError("Frozen map evaluator changed")
    matcher_source = Path(project) / "codex" / "experiments" / "pilot_39" / "code" / "localization_protocol.py"
    if sha(matcher_source) != MATCHER_SOURCE_SHA:
        raise RuntimeError("Frozen one-to-one localization matcher changed")
    if str(code) not in sys.path:
        sys.path.append(str(code))
    module = import_file(source, "geometry_frozen_map_evaluation")
    if tuple(module.MAP_ORDER) != MAP_ORDER:
        raise RuntimeError("Map order changed")
    return module, module.load_protocol(project)


def require_finite(value, location="root"):
    """None is allowed only when explicitly used for undefined negative metrics."""
    if isinstance(value, dict):
        for key, child in value.items():
            require_finite(child, location + "." + str(key))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            require_finite(child, location + "[" + str(index) + "]")
    elif isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        raise ValueError("Non-finite result at " + location)
    elif isinstance(value, np.ndarray) and not np.isfinite(value).all():
        raise ValueError("Non-finite array at " + location)


def uniform_cases(records, count=6):
    """Path-only deterministic selection, computed before any model inference."""
    ordered = sorted(records, key=lambda row: str(Path(row["path"]).resolve()).casefold())
    if count < 1 or len(ordered) < count:
        raise ValueError("Not enough records for the predeclared image plate")
    indices = [int(round(index * (len(ordered) - 1) / (count - 1))) if count > 1 else 0
               for index in range(count)]
    if len(set(indices)) != count:
        raise AssertionError("Nonunique uniform selection")
    return [ordered[index] for index in indices]


def classification_summary(rows):
    confusion = np.zeros((2, 2), dtype=np.int64)
    for row in rows:
        confusion[int(row["label"]), int(row["pred_cls"])] += 1
    tp, fp, fn = int(confusion[1, 1]), int(confusion[0, 1]), int(confusion[1, 0])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return dict(image_count=len(rows), correct_count=int(confusion.trace()),
                accuracy=float(confusion.trace()) / len(rows) if rows else 0.0,
                vortex_precision=precision, vortex_recall=recall,
                vortex_f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                confusion_matrix=confusion.tolist(), negative_image_count=int(confusion[0].sum()),
                negative_false_positive_count=fp,
                negative_classifier_fpr=fp / int(confusion[0].sum()) if confusion[0].sum() else None)


def gated_metrics(ungated, pred_cls, gt_count):
    if int(pred_cls) == 1:
        return {key: ungated[key] for key in ("tp", "fp", "fn", "prediction_count", "gt_count", "precision", "recall", "f1")}
    return dict(tp=0, fp=0, fn=int(gt_count), prediction_count=0, gt_count=int(gt_count),
                precision=0.0, recall=0.0, f1=0.0)


def negative_summary(rows):
    if not rows:
        raise ValueError("No negative rows")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate negative IDs")
    predictions = sum(int(row["prediction_count"]) for row in rows)
    return dict(image_count=len(rows), gt_count=0, localization_f1=None, localization_recall=None,
                candidate_count=predictions, fp_per_image=predictions / len(rows),
                empty_prediction_rate=sum(int(row["prediction_count"]) == 0 for row in rows) / len(rows),
                classifier_false_positive_count=sum(int(row["pred_cls"]) == 1 for row in rows),
                classifier_fpr=sum(int(row["pred_cls"]) == 1 for row in rows) / len(rows),
                mean_vortex_probability=float(np.mean([row["vortex_probability"] for row in rows])),
                scope="40 image-level negative images; AI visual selection, not expert spatial annotation")


def input_records(project, old, config):
    supplement = Path(project) / "补充实验_任务1_2_4_5"
    old_protocol_path = supplement / "protocol.json"
    old_protocol = read_json(old_protocol_path)
    val = old.imagefolder_records(Path(old_protocol["classification_data_root"]) / "val", ["0", "1"])
    gt_path = Path(project) / "data" / "Aurora" / "box.txt"
    if sha(gt_path) != GT_SOURCE_SHA:
        raise RuntimeError("The original accepted 39-image/45-box annotation file changed")
    loc = old.parse_box_file(gt_path, Path(project) / "data" / "Aurora" / "loc_test")
    negative_path = supplement / "labels" / "strong_arc_negatives.csv"
    if sha(negative_path) != NEGATIVE_MANIFEST_SHA:
        raise RuntimeError("The original accepted 40-image negative manifest changed")
    with negative_path.open(encoding="utf-8-sig", newline="") as handle:
        selected = list(csv.DictReader(handle))
    # The frozen file is already the selected 40; do not re-screen or supplement it.
    negatives = []
    val_paths = {str(Path(row["path"]).resolve()) for row in val if int(row["label"]) == 0}
    for row in selected:
        if row.get("selected_for_evaluation", "").lower() != "true" or int(row["class_label"]) != 0:
            raise RuntimeError("Frozen negative manifest contains an ineligible record")
        path = str(Path(row["path"]).resolve())
        if path not in val_paths:
            raise RuntimeError("Negative image not in unchanged validation class 0")
        negatives.append(dict(path=path, filename=row["filename"], label=0, boxes=[],
                              review_type=row["review_type"]))
    if len(val) != int(config["validation_samples"]) or len(val) != 1095:
        raise RuntimeError("Expected unchanged 1095-image validation set")
    if len(loc) != 39 or sum(len(row["boxes"]) for row in loc) != 45 or len(negatives) != 40:
        raise RuntimeError("Frozen 39-image/45-box/40-negative diagnostic changed")
    historical_path = Path(old_protocol["results_root"]) / "new_models" / "trained_spatial_channel_seed_2026" / "localization_fixed_vortex" / "config.json"
    if sha(historical_path) != HISTORICAL_LOC_CONFIG_SHA:
        raise RuntimeError("Historical accepted localization input binding changed")
    historical = read_json(historical_path)
    if historical["checkpoint"]["checkpoint_sha256"] != config["source_checkpoint_sha256"]:
        raise RuntimeError("Historical localization binding belongs to a different source checkpoint")
    historical_inputs = {row["id"]: row for row in historical["input_manifest"]}
    if len(historical_inputs) != 39 or set(historical_inputs) != {old.case_id(row) for row in loc}:
        raise RuntimeError("Historical localization input IDs changed")
    for row in loc:
        expected = historical_inputs[old.case_id(row)]
        if row["path"] != expected["path"] or row["boxes"] != expected["boxes"] or sha(row["path"]) != expected["sha256"]:
            raise RuntimeError("Localization image or GT differs from completed prior experiment")
    for group in (val, loc, negatives):
        if len({old.case_id(row) for row in group}) != len(group):
            raise RuntimeError("Duplicate input IDs")
    signatures = {str(path.resolve()): sha(path) for path in (old_protocol_path, gt_path, negative_path, historical_path)}
    return val, loc, negatives, signatures


def load_input_manifest(groups, old):
    manifest = []
    for group_name, records in groups.items():
        for row in records:
            path = Path(row["path"]).resolve()
            manifest.append(dict(group=group_name, id=old.case_id(row), path=str(path),
                                 sha256=sha(path), bytes=path.stat().st_size,
                                 label=row.get("label"), boxes=row.get("boxes")))
    return manifest


def verify_training_validation_manifest(path, current_manifest, expected_digest):
    """Bind evaluation pixels and labels to the exact already-trained split."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        trained = list(csv.DictReader(handle))
    for row in trained:
        row["class_id"], row["size_bytes"] = int(row["class_id"]), int(row["size_bytes"])
    serialized = [{key: row[key] for key in ("split", "class_id", "relative_path", "size_bytes", "sha256")}
                  for row in trained]
    digest = hashlib.sha256(json.dumps(serialized, sort_keys=True).encode()).hexdigest()
    if digest != expected_digest:
        raise RuntimeError("Frozen training data manifest digest changed")
    original = {row["absolute_path"]: row for row in trained if row["split"] == "val"}
    current = {row["path"]: row for row in current_manifest if row["group"] == "classification"}
    if len(original) != 1095 or len(current) != 1095 or original.keys() != current.keys():
        raise RuntimeError("Validation input paths differ from frozen training manifest")
    for path_name, row in current.items():
        expected = original[path_name]
        if row["sha256"] != expected["sha256"] or int(row["bytes"]) != expected["size_bytes"] or int(row["label"]) != expected["class_id"]:
            raise RuntimeError("Validation pixels/label differ from the completed training: " + path_name)


def verify_signatures(signatures):
    for path, expected in signatures.items():
        if sha(path) != expected:
            raise RuntimeError("Input/source/checkpoint changed during evaluation: " + path)


def classify(model, records, directory, old, device, identity, expected_correct=None, batch_size=2):
    import torch
    freeze(directory / "identity.json", identity)
    result_path = directory / "predictions.json"
    saved = read_json(result_path) if result_path.exists() else []
    known = {row["id"]: row for row in saved}
    required = {old.case_id(row) for row in records}
    if len(known) != len(saved) or not set(known).issubset(required):
        raise RuntimeError("Unknown or duplicate cached classification IDs")
    original = {old.case_id(row): row for row in records}
    for identifier, row in known.items():
        source = original[identifier]
        if row["path"] != source["path"] or int(row["label"]) != int(source["label"]):
            raise RuntimeError("Cached classification source/label mismatch")
        logits, probabilities = np.asarray(row["logits"]), np.asarray(row["probabilities"])
        if logits.shape != (2,) or probabilities.shape != (2,) or not np.isfinite(logits).all() or not np.isfinite(probabilities).all():
            raise RuntimeError("Invalid cached classification arrays")
        expected_probability = np.exp(logits - logits.max()); expected_probability /= expected_probability.sum()
        if not np.allclose(probabilities, expected_probability, rtol=1e-6, atol=1e-7) or int(row["pred_cls"]) != int(logits.argmax()) or int(row["correct"]) != int(int(row["label"]) == int(row["pred_cls"])):
            raise RuntimeError("Cached classification decision/probability mismatch")
    pending = [row for row in records if old.case_id(row) not in known]
    for start in range(0, len(pending), batch_size):
        group = pending[start:start + batch_size]
        arrays = [old.load_grayscale(row["path"], IMAGE_SIZE)[0] for row in group]
        tensor = old.pixels_to_tensor(np.stack(arrays)).to(device)
        with torch.inference_mode():
            logits = model.forward_logits(tensor) if hasattr(model, "forward_logits") else model.forward_bundle(tensor, return_maps=False)["logits"]
            if tuple(logits.shape) != (len(group), 2) or not bool(torch.isfinite(logits).all()):
                raise RuntimeError("Invalid classification logits")
            probabilities = logits.softmax(1).float().cpu().numpy()
            logits_cpu = logits.float().cpu().numpy()
        for row, probability, logit in zip(group, probabilities, logits_cpu):
            pred = int(np.argmax(logit))
            known[old.case_id(row)] = dict(id=old.case_id(row), filename=row["filename"], path=row["path"],
                                          label=int(row["label"]), pred_cls=pred,
                                          correct=int(pred == int(row["label"])),
                                          vortex_probability=float(probability[1]),
                                          probabilities=probability.tolist(), logits=logit.tolist())
        write_json(result_path, list(known.values()))
        if start % 100 == 0 or start + batch_size >= len(pending):
            print(f"{identity['name']} classification {min(start + batch_size, len(pending))}/{len(pending)}", flush=True)
    rows = [known[old.case_id(row)] for row in records]
    require_finite(rows)
    summary = classification_summary(rows)
    if expected_correct is not None and summary["correct_count"] != int(expected_correct):
        raise RuntimeError("Classification strict-reload oracle changed: " + str(summary))
    write_json(directory / "summary.json", summary)
    write_csv(directory / "per_image.csv", rows)
    return rows, summary


def bundle_arrays(bundle):
    if tuple(bundle["maps_native"]) != MAP_ORDER or tuple(bundle["maps"]) != MAP_ORDER:
        raise RuntimeError("Map keys/order mismatch")
    result = {}
    for prefix, names in (("native__", bundle["maps_native"]), ("resized__", bundle["maps"])):
        for name, tensor in names.items():
            array = tensor.detach().float().cpu().numpy()
            expected_side = 20 if prefix == "native__" else IMAGE_SIZE
            if array.shape != (1, 1, expected_side, expected_side) or not np.isfinite(array).all():
                raise RuntimeError("Invalid map shape/finiteness")
            result[prefix + name] = array[0, 0]
    for name in ("geometry_targets", "geometry_full", "geometry_pred"):
        array = bundle[name].detach().float().cpu().numpy()
        side = IMAGE_SIZE if name == "geometry_full" else 20
        if array.shape != (1, 5, side, side) or not np.isfinite(array).all():
            raise RuntimeError("Invalid geometry array " + name)
        result[name] = array[0]
    for name in MAP_ORDER:
        if result["resized__" + name].shape != (IMAGE_SIZE, IMAGE_SIZE):
            raise RuntimeError("Resized localization map is not 440 x 440")
    return result


def localization(model, records, directory, old, matcher, device, identity, negative=False):
    import torch
    freeze(directory / "identity.json", identity)
    cache = directory / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    rows, detailed = [], []
    for index, record in enumerate(records):
        identifier = old.case_id(record)
        meta_path, array_path = cache / (identifier + ".json"), cache / (identifier + ".npz")
        pixels, original = old.load_grayscale(record["path"], IMAGE_SIZE)
        gt = old.scale_boxes(record.get("boxes", []), record.get("box_coordinate_size") or original,
                             (IMAGE_SIZE, IMAGE_SIZE))
        if meta_path.exists():
            meta = read_json(meta_path)
            if not array_path.exists() or sha(array_path) != meta["npz_sha256"]:
                raise RuntimeError("Incomplete or changed localization cache; preserve and investigate")
            if meta["id"] != identifier or meta["gt_boxes"] != gt or meta["input_sha256"] != sha(record["path"]) or meta["path"] != record["path"]:
                raise RuntimeError("Cached input or boxes changed")
            with np.load(array_path, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
        else:
            tensor = old.pixels_to_tensor(pixels).to(device)
            with torch.inference_mode():
                bundle = model.forward_bundle(tensor, return_maps=True)
            arrays = bundle_arrays(bundle)
            logit = bundle["logits"].detach().float().cpu().numpy()[0]
            if logit.shape != (2,) or not np.isfinite(logit).all():
                raise RuntimeError("Nonfinite localization classification logits")
            probability = np.exp(logit - logit.max()); probability /= probability.sum()
            for name in MAP_ORDER:
                arrays["normalized__" + name] = old.minmax_normalize(arrays["resized__" + name])
            temporary = array_path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **arrays)
            temporary.replace(array_path)
            meta = dict(id=identifier, filename=record["filename"], path=record["path"],
                        input_sha256=sha(record["path"]), original_size=original,
                        evaluation_size=[IMAGE_SIZE, IMAGE_SIZE], gt_boxes=gt,
                        logits=logit.tolist(), vortex_probability=float(probability[1]),
                        pred_cls=int(logit.argmax()), selected_class=1, npz_sha256=sha(array_path),
                        geometry_semantics="noisy image-derived ridge, weighted axial direction, coherence, bend; not ground truth")
            write_json(meta_path, meta)
        require_finite(arrays)
        for prefix, side in (("native__", 20), ("resized__", IMAGE_SIZE), ("normalized__", IMAGE_SIZE)):
            if any(arrays[prefix + name].shape != (side, side) for name in MAP_ORDER):
                raise RuntimeError("Cached localization map grid changed")
        for key, side in (("geometry_targets", 20), ("geometry_pred", 20), ("geometry_full", IMAGE_SIZE)):
            if arrays[key].shape != (5, side, side):
                raise RuntimeError("Cached geometry grid changed")
        require_finite(meta)
        if int(meta["selected_class"]) != 1 or int(meta["pred_cls"]) != int(np.argmax(meta["logits"])):
            raise RuntimeError("Cached localization class strategy changed")
        for name in MAP_ORDER:
            normalized = arrays["normalized__" + name]
            expected = old.minmax_normalize(arrays["resized__" + name])
            if not np.array_equal(normalized, expected) or normalized.min() < 0 or normalized.max() > 1:
                raise RuntimeError("Per-image map normalization changed")
            evaluation = old.evaluate_map(normalized, gt, 0.2, 0.5, matcher)
            common = dict(id=identifier, filename=record["filename"], map=name,
                          pred_cls=meta["pred_cls"], vortex_probability=meta["vortex_probability"])
            if negative:
                if gt:
                    raise AssertionError("Negative-set boxes must be empty")
                rows.append({**common, "gate": "ungated", "prediction_count": evaluation["prediction_count"],
                             "localization_f1": None, "localization_recall": None})
                rows.append({**common, "gate": "classifier_gated", "prediction_count": evaluation["prediction_count"] if meta["pred_cls"] == 1 else 0,
                             "localization_f1": None, "localization_recall": None})
            else:
                keys = ("prediction_count", "gt_count", "tp", "fp", "fn", "precision", "recall", "f1")
                rows.append({**common, "gate": "ungated", **{key: evaluation[key] for key in keys}})
                rows.append({**common, "gate": "classifier_gated", **gated_metrics(evaluation, meta["pred_cls"], len(gt))})
            detailed.append({**common, "gt_boxes": gt, "predictions": evaluation["predictions"], "matches": evaluation["matches"]})
        print(f"{identity['name']} {'negatives' if negative else 'localization'} {index + 1}/{len(records)}", flush=True)
    if len(rows) != len(records) * len(MAP_ORDER) * 2:
        raise AssertionError("Localization table incomplete")
    summaries = []
    for name in MAP_ORDER:
        for gate in ("ungated", "classifier_gated"):
            subset = [row for row in rows if row["map"] == name and row["gate"] == gate]
            result = negative_summary(subset) if negative else old.pooled_metrics(subset)
            if not negative and (result["image_count"] != 39 or result["gt_count"] != 45):
                raise RuntimeError("Localization GT totals changed")
            summaries.append(dict(name=identity["name"], map=name, gate=gate, **result))
    require_finite(rows); require_finite(summaries); require_finite(detailed)
    write_csv(directory / "per_image.csv", rows)
    write_json(directory / "boxes_and_matches.json", detailed)
    write_csv(directory / "summary.csv", summaries)
    write_json(directory / "summary.json", summaries)
    write_json(directory / "completion.json", dict(status="complete", image_count=len(records),
               map_count=4, gate_count=2, gt_count=0 if negative else 45, protocol=PROTOCOL))
    return summaries


def render_case_plates(root, selected, old):
    """Image plates only; all model outputs must already exist. No inference here."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    mpl_cache = assert_inside(root, root / "checks" / "matplotlib_cache")
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    skill_scripts = Path(r"C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts")
    exporter_path, layout_path = skill_scripts / "export_figure.py", skill_scripts / "visual_qa.py"
    if not exporter_path.is_file() or not layout_path.is_file():
        raise FileNotFoundError("Required scientific image-plate export/layout gate is unavailable")
    exporter = import_file(exporter_path, "geometry_caseplate_controlled_export")
    layout = import_file(layout_path, "geometry_caseplate_layout_audit")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    directory = assert_inside(root, root / "results" / "evaluation" / "case_plates")
    directory.mkdir(parents=True, exist_ok=True)
    contract = dict(purpose="Compare preselected cases; no improvement claim or effect-based selection",
                    selection="six uniformly spaced positions in casefold-sorted absolute paths, before inference",
                    sample_count=len(selected), rows=list(PRIMARY_NAMES),
                    columns=["original", "noisy ridge prior", "axial tangent prior", "PSA", "class-1 SAF", "PSA x SAF", "fusion candidate boxes + GT"],
                    map_display="per-image per-map minmax [0,1]; same viridis scale, never confidence",
                    image_pixels=[440, 440], box_legend="GT dashed blue; prediction solid orange",
                    direction="axial tangent segments, no arrow head; a noisy image-derived prior, not GT",
                    final_size_inches=[21.7, 11.1], dpi=300,
                    raster_materials="original images and scalar maps are scientific raster material; SVG/PDF text and boxes remain editable",
                    controlled_exporter=dict(path=str(exporter_path), sha256=sha(exporter_path)),
                    formats=["png", "pdf", "svg"], visual_qa="Actual read of every color/grayscale plate remains required")
    freeze(directory / "figure_contract.json", contract)
    manifest = []
    for record in selected:
        identifier = old.case_id(record)
        pixels = old.load_grayscale(record["path"], IMAGE_SIZE)[0]
        fig = plt.figure(figsize=(21.7, 11.1), constrained_layout=True)
        grid_spec = fig.add_gridspec(3, 8, width_ratios=[1] * 7 + [0.055])
        axes = np.asarray([[fig.add_subplot(grid_spec[row_index, col]) for col in range(7)] for row_index in range(3)])
        colorbar_axis = fig.add_subplot(grid_spec[:, 7])
        cache_sources = []
        for row_index, name in enumerate(PRIMARY_NAMES):
            cache = root / "results" / "evaluation" / name / "localization" / "cache"
            cache_sources.extend(dict(path=str(path), sha256=sha(path))
                                 for path in (cache / (identifier + ".json"), cache / (identifier + ".npz")))
            meta = read_json(cache / (identifier + ".json"))
            with np.load(cache / (identifier + ".npz"), allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            ridge = arrays["geometry_full"][0]
            weighted_cos, weighted_sin = arrays["geometry_targets"][1:3]
            theta = 0.5 * np.arctan2(weighted_sin, weighted_cos)
            weights = arrays["geometry_targets"][0]
            for axis in axes[row_index]:
                axis.set_xlim(-0.5, 439.5); axis.set_ylim(439.5, -0.5)
                axis.set_xticks([]); axis.set_yticks([]); axis.set_aspect("equal")
            axes[row_index, 0].imshow(pixels, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[row_index, 0].set_ylabel(name.replace("_", " ") + f"\nP(vortex)={meta['vortex_probability']:.3f}", fontsize=11)
            axes[row_index, 1].imshow(ridge, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[row_index, 2].imshow(pixels, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            height, width = theta.shape
            for iy in range(height):
                for ix in range(width):
                    if weights[iy, ix] < 0.05:
                        continue
                    cx, cy = (ix + 0.5) * IMAGE_SIZE / width - 0.5, (iy + 0.5) * IMAGE_SIZE / height - 0.5
                    dx, dy = 8 * np.cos(theta[iy, ix]), 8 * np.sin(theta[iy, ix])
                    axes[row_index, 2].plot([cx - dx, cx + dx], [cy - dy, cy + dy], color="#56B4E9", lw=0.9, alpha=float(np.clip(weights[iy, ix], 0.15, 1)))
            for col, map_name in ((3, "M2_PSA_only"), (4, "M0_SAF_only"), (5, "M3_PSA_x_SAF")):
                image = axes[row_index, col].imshow(arrays["normalized__" + map_name], cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            axes[row_index, 6].imshow(pixels, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            predictions = old.component_boxes(arrays["normalized__M3_PSA_x_SAF"], 0.2)
            for box in meta["gt_boxes"]:
                x1, y1, x2, y2 = box
                axes[row_index, 6].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#0072B2", lw=1.6, linestyle="--"))
            for prediction in predictions:
                x1, y1, x2, y2 = prediction["box"]
                axes[row_index, 6].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#E69F00", lw=1.1))
            axes[row_index, 6].set_xlabel(f"{len(predictions)} predictions; {len(meta['gt_boxes'])} GT", fontsize=10)
        for axis, title in zip(axes[0], ["Original", "Noisy ridge prior", "Axial tangent prior", "PSA", "Class-1 SAF", "PSA x SAF", "Boxes: GT dashed / prediction solid"]):
            axis.set_title(title, fontsize=11)
        fig.suptitle(record["filename"] + " | fixed class 1; map threshold 0.2; IoU > 0.5", fontsize=13)
        colorbar = fig.colorbar(image, cax=colorbar_axis)
        colorbar.set_label("Per-map minmax response (not probability)", fontsize=10)
        stem = directory / ("compare_" + identifier)
        issues = layout.audit_layout(fig)
        if any(severity == "FAIL" for severity, _message in issues):
            plt.close(fig)
            raise RuntimeError("Image-plate glyph/layout gate failed: " + str(issues))
        # The helper passes DPI only for raster formats. The figure DPI also
        # controls embedded scientific image material in the PDF/SVG exports.
        fig.set_dpi(300)
        exported = [Path(path) for path in exporter.export_figure(
            fig, basename=str(stem), formats=["png", "pdf", "svg"],
            size_inches=(21.7, 11.1), dpi=300, grayscale_preview=False,
            tight=False, pad_inches=0, transparent=False)]
        for path in exported:
            manifest.append(dict(path=str(path), sha256=sha(path), case_id=identifier, role="color image plate",
                                 source_maps=cache_sources, layout_issues=issues,
                                 controlled_exporter=contract["controlled_exporter"]))
        plt.close(fig)
        with Image.open(stem.with_suffix(".png")) as source:
            if source.size != (6510, 3330) or min(source.info.get("dpi", (0, 0))) < 299.9:
                raise RuntimeError("Image-plate PNG final size/DPI gate failed")
        if "<text" not in stem.with_suffix(".svg").read_text(encoding="utf-8"):
            raise RuntimeError("Image-plate SVG lost editable text")
        verify_signatures({item["path"]: item["sha256"] for item in cache_sources})
        gray_path = stem.with_name(stem.name + "_grayscale").with_suffix(".png")
        with Image.open(stem.with_suffix(".png")) as source:
            source.convert("L").save(gray_path, dpi=(300, 300))
        manifest.append(dict(path=str(gray_path), sha256=sha(gray_path), case_id=identifier, role="grayscale visual QA"))
    write_json(directory / "manifest.json", manifest)
    write_json(directory / "visual_qa_pending.json", dict(status="pending_actual_color_and_grayscale_read", files=manifest,
               checklist=["glyphs", "cropping", "text overlap", "panel alignment", "panel spacing", "color and grayscale", "data coverage", "shared map scales"],
               warning="Programmatic checks do not constitute actual visual review"))
    return manifest


def report(root, classification, loc, negative, best_secondary, definitions):
    by_name = {row["name"]: row for row in classification}
    lines = ["# 几何引导 PPCAM 配对微调试验", "", "本报告是单种子、同一旧权重起点的12轮配对微调试验。主结果固定为第12轮，不按39图定位结果选择模型或参数。", "",
             "| 权重 | 验证分类准确率 | 涡旋分类F1 |", "|---|---:|---:|"]
    for name in PRIMARY_NAMES:
        row = by_name[name]
        lines.append(f"| {name} | {row['accuracy']:.2%} | {row['vortex_f1']:.2%} |")
    lines += ["", "验证分类共1095图；分类F1与下表的框定位F1口径不同。", "", "| 权重 | 定位图 | 门控 | Precision | Recall | F1 | TP/FP/FN |", "|---|---|---:|---:|---:|---:|"]
    for row in loc:
        lines.append(f"| {row['name']} | {row['map']} | {row['gate']} | {row['precision']:.2%} | {row['recall']:.2%} | {row['f1']:.2%} | {row['tp']}/{row['fp']}/{row['fn']} |")
    lines += ["", "定位主结果为固定涡旋类1、未分类门控；门控结果单列。39图45框是本地诊断，不能作为论文原150图复现或任务3泛化结论。阈值固定0.2、8连通全部候选、IoU严格大于0.5、一对一匹配。", "",
              "geometry_prior_off 使用同一 geometry_final 权重，将几何注入/注意力先验强度关为0；它是机制诊断，训练学到的其余权重仍保留，不用于挑参。", "",
              "| 权重 | 负图定位图 | 门控 | FP/图 | 空预测率 | 分类误报率 |", "|---|---|---|---:|---:|---:|"]
    for row in negative:
        lines.append(f"| {row['name']} | {row['map']} | {row['gate']} | {row['fp_per_image']:.3f} | {row['empty_prediction_rate']:.2%} | {row['classifier_fpr']:.2%} |")
    lines += ["", "40张无涡旋强弧负图沿用旧AI筛选清单，非专家空间标注。无目标集合的定位Recall/F1未定义，JSON中为null；minmax能使非恒定负图也产生候选，不能把热图当目标概率。", "",
              "best验证分类权重（包含epoch0）作为次要结果记录，定位不重复扫描；详见best_secondary.json。", "",
              "自动脊线、方向、相干性和弯曲提示是图像导出的有噪声先验，不是人工几何真值。单帧试验没有时间演变建模，不计算物理涡量。", "",
              "保留原始训练/验证划分及已知同源性风险。本试验尚不能证明消除了shortcut，也不能保证定位改善；需结合配对结果与预选6图审查。", "",
              "六张图按绝对路径排序均匀预选，未按效果挑选。图像对照在results/evaluation/case_plates，PNG/PDF/SVG及灰度预览均绑定SHA；实际逐图读图QA必须另行完成，当前数值完成不等于图表最终验收。", ""]
    target = assert_inside(root, root / "实验结果摘要.md")
    target.write_text("\n".join(lines), encoding="utf-8")


def evaluate_run(experiment_root, device="cuda:0"):
    import torch
    root = Path(experiment_root).resolve()
    if root != Path(__file__).resolve().parents[1]:
        raise ValueError("Evaluator must run in its own independent experiment folder")
    project = root.parent
    config = read_json(root / "config.json")
    torch.set_num_threads(int(config.get("torch_threads", 4)))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(config.get("deterministic", True))
    torch.use_deterministic_algorithms(bool(config.get("deterministic", True)))
    old, matcher = load_legacy(project)
    from geometry_model import build_model, load_checkpoint
    output = assert_inside(root, root / "results" / "evaluation")
    output.mkdir(parents=True, exist_ok=True)
    binding = read_json(root / "results" / "binding.json")
    signatures = dict(binding["source_sha256"])
    signatures[str(Path(config["source_checkpoint"]).resolve())] = config["source_checkpoint_sha256"]
    verify_signatures(signatures)
    val, loc_records, negatives, input_signatures = input_records(project, old, config)
    signatures.update(input_signatures)
    manifest = load_input_manifest(dict(classification=val, localization=loc_records, strong_arc_negatives=negatives), old)
    training_manifest_path = root / "results" / "input_manifest.csv"
    verify_training_validation_manifest(training_manifest_path, manifest, binding["data_sha256"])
    signatures[str(training_manifest_path.resolve())] = sha(training_manifest_path)
    for item in manifest:
        signatures[item["path"]] = item["sha256"]
    freeze(output / "input_manifest.json", manifest)
    selected = uniform_cases(loc_records, 6)
    freeze(output / "preregistered_cases.json", dict(selection="uniform path-order indices; frozen before model inference", records=selected))
    freeze(output / "protocol.json", dict(protocol=PROTOCOL, scope=config["scope"],
           primary=list(PRIMARY_NAMES), diagnostic="geometry_prior_off localization only", image_size=IMAGE_SIZE,
           classification_count=1095, localization_image_count=39, localization_box_count=45, negative_count=40,
           source_checkpoint_sha256=config["source_checkpoint_sha256"], config_sha256=sha(root / "config.json")))
    definitions = [dict(name="source", arm="baseline", path=str(Path(config["source_checkpoint"]).resolve()), epoch=96, expected_correct=885)]
    best_secondary = []
    for arm in ("baseline", "geometry"):
        training = root / "results" / "training" / arm
        status = read_json(training / "run_status.json")
        if status["status"] != "completed" or int(status["completed_epoch"]) != int(config["epochs"]) or int(config["epochs"]) != 12:
            raise RuntimeError("Both paired arms must finish all 12 epochs before evaluation")
        for kind in ("best", "final"):
            path = training / (kind + ".pt")
            expected = status[kind + "_checkpoint_sha256"]
            if sha(path) != expected or not bool(status[kind]["strict_reload"]):
                raise RuntimeError("Training checkpoint strict reload/hash incomplete")
            signatures[str(path.resolve())] = expected
        definitions.append(dict(name=arm + "_final", arm=arm, path=str((training / "final.pt").resolve()), epoch=12,
                                expected_correct=int(status["final"]["correct"])))
        best_secondary.append(dict(arm=arm, checkpoint=str((training / "best.pt").resolve()),
            sha256=status["best_checkpoint_sha256"], epoch=int(status["best_epoch"]),
            selection="validation classification accuracy only; includes epoch 0; earlier epoch wins ties",
            strict_reload=True, classification_metrics=status["best"],
            localization_evaluated=False, reason="primary checkpoint fixed to final epoch 12; no duplicate best-weight localization search"))
    freeze(output / "checkpoint_definitions.json", definitions)
    write_json(output / "best_secondary.json", best_secondary)
    summaries_cls, summaries_loc, summaries_neg, strict_reports = [], [], [], []
    for definition in definitions:
        path = definition["path"]
        if definition["name"] == "source":
            model = build_model(checkpoint=path, arm="baseline", seed=int(config["seed"]), device=device)
            payload = {"epoch": 96, "metadata": {"geometry_strength": 0.0}}
            strict = {"kind": "old source checkpoint", "strict": True,
                      "note": "all original state keys strict-loaded; only new zero-strength geometry modules initialized"}
        else:
            model, payload = load_checkpoint(path, device=device)
            if payload["arm"] != definition["arm"] or int(payload["epoch"]) != 12 or payload["config"] != config:
                raise RuntimeError("Checkpoint arm/epoch/config mismatch")
            metadata = payload["metadata"]
            if metadata["source_checkpoint_sha256"] != config["source_checkpoint_sha256"] or metadata["data_sha256"] != binding["data_sha256"] or metadata["source_sha256"] != binding["source_sha256"]:
                raise RuntimeError("Checkpoint source/data provenance differs from signed training")
            strict = {"kind": "new independent-folder checkpoint", "strict": True}
        model.eval()
        identity = dict(name=definition["name"], checkpoint=path, checkpoint_sha256=sha(path),
                        source_signatures=binding["source_sha256"], protocol=PROTOCOL,
                        config_sha256=sha(root / "config.json"),
                        saved_geometry_strength=float(payload["metadata"]["geometry_strength"]),
                        runtime_geometry_strength=float(model.geometry_strength),
                        device=str(device), inference_dtype="float32", torch_version=torch.__version__,
                        input_manifest_sha256=sha(output / "input_manifest.json"))
        if identity["saved_geometry_strength"] != identity["runtime_geometry_strength"]:
            raise RuntimeError("Load did not preserve checkpoint geometry strength")
        strict_reports.append(dict(**identity, **strict, epoch=payload["epoch"]))
        directory = output / definition["name"]
        _, class_summary = classify(model, val, directory / "classification", old, device, identity, definition["expected_correct"])
        summaries_cls.append(dict(name=definition["name"], **class_summary))
        summaries_loc.extend(localization(model, loc_records, directory / "localization", old, matcher, device, identity))
        summaries_neg.extend(localization(model, negatives, directory / "strong_arc_negatives", old, matcher, device, identity, negative=True))
        if definition["name"] == "geometry_final":
            model.set_geometry_strength(0.0)
            diagnostic = dict(identity, name="geometry_prior_off", runtime_geometry_strength=0.0,
                              diagnostic="same trained weights; geometric injection/attention prior disabled; no localization tuning")
            summaries_loc.extend(localization(model, loc_records, output / "geometry_prior_off" / "localization", old, matcher, device, diagnostic))
            model.set_geometry_strength(identity["runtime_geometry_strength"])
        del model
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    require_finite(summaries_cls); require_finite(summaries_loc); require_finite(summaries_neg)
    if len(summaries_cls) != 3 or len(summaries_loc) != 32 or len(summaries_neg) != 24:
        raise RuntimeError("Evaluation coverage incomplete")
    write_csv(output / "classification_summary.csv", summaries_cls)
    write_csv(output / "localization_summary.csv", summaries_loc)
    write_csv(output / "strong_arc_negative_summary.csv", summaries_neg)
    write_json(output / "strict_reload_reports.json", strict_reports)
    plates = render_case_plates(root, selected, old)
    verify_signatures(signatures)
    report(root, summaries_cls, summaries_loc, summaries_neg, best_secondary, definitions)
    artifacts = [dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=sha(path))
                 for path in sorted(output.rglob("*")) if path.is_file()
                 and path.name not in {"completion.json", "output_manifest.json"} and not path.name.endswith(".tmp")]
    write_json(output / "output_manifest.json", artifacts)
    result = dict(status="complete_numerical_and_rendering_pending_actual_visual_qa", at=datetime.now(timezone.utc).isoformat(),
                  classification_models=3, classification_images_per_model=1095,
                  localization_primary_models=3, localization_diagnostic_models=1,
                  localization_images_per_model=39, localization_boxes_per_model=45,
                  negative_models=3, negative_images_per_model=40, map_count=4, gate_count=2,
                  saved_native_case_count=39 * 4, preselected_case_count=6,
                  source_and_input_signatures_rechecked=True, strict_reload=True,
                  nonfinite_results=0, threshold_selection_count=0,
                  actual_visual_qa="pending; must read all 6 color and 6 grayscale plates and save hashes",
                  output_manifest_sha256=sha(output / "output_manifest.json"),
                  classification=summaries_cls, localization=summaries_loc, negatives=summaries_neg,
                  plate_manifest=plates)
    write_json(output / "completion.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    evaluate_run(args.experiment_root, args.device)


if __name__ == "__main__":
    main()
