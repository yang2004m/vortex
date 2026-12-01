"""Read-only CPU acceptance audit of the independent training-image gallery.

No checkpoint is executed. D: is read only. Reports are written exclusively to
this gallery project's C: review directory. An unfinished run returns pending.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import traceback
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
CODE = PROJECT / "补充实验_任务1_2_4_5/code"
DEFAULT_OUTPUT = Path(r"D:\CodexExperiments\classification\20261016_train_localization_seed2026")
CHECKPOINT = Path(r"D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt")
TRAIN_MANIFEST = CHECKPOINT.parent / "input_manifest.csv"
CHECKPOINT_SHA = "4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e"
MAP_SHA = "960a293f97fd6f5f6269d2534a7fef61249e433ad2cacbf434a7e75f860eaed5"
FACTORY = PROJECT / "codex/paper_experiment_codes/01_PPCAM分类训练/model.py"
FACTORY_SHA = "11046c0a2c0d5fe6696cd099a7f05b1ed1b6773051e8e6d55212f9d7a510e183"
TRAIN_MANIFEST_SHA = "e430741731854b1f4dc96efcb102d852866f7ca16440ce52171844986607e3b9"
RUNNER = ROOT / "code/run_train_localization_gallery.py"
RUNNER_SHA = "e4fc7e606c42d41a573a459fd43ad8e8958e30a1dda8148dc5e385c3a4ac5afd"
GALLERY = ROOT / "code/gallery_html.py"
GALLERY_SHA = "a01357189636aa42253cf989c9b0f6fd1086f319130d6c04ca2035e9e42bd94e"
MAP_ORDER = ("M0_SAF_only", "M1_SA_x_SAF", "M2_PSA_only", "M3_PSA_x_SAF")
SUMMARY_KEYS = ("index", "id", "relative_path", "label", "pred_cls", "p_vortex", "box_count", "panel_path")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    # JSON's NaN/Infinity extensions are never permitted in output metadata.
    def reject(value):
        raise ValueError("Non-standard non-finite JSON value: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=reject)


class Audit:
    def __init__(self):
        self.checks = 0
        self.errors = []
        self.not_applicable = 0
        self.output_sha256 = {}
        self.samples = []

    def check(self, condition, message, **context):
        self.checks += 1
        if not bool(condition):
            self.errors.append({"message": message, **context})
        return bool(condition)

    def require(self, condition, message, **context):
        if not self.check(condition, message, **context):
            raise ValueError(message)

    def observe(self, output, path):
        path = Path(path).resolve()
        relative = path.relative_to(output).as_posix()
        value = sha(path)
        if relative in self.output_sha256:
            self.check(self.output_sha256[relative] == value, "Output changed during acceptance audit", file=relative)
        else:
            self.output_sha256[relative] = value
        return value


def expected_inputs(audit, verify_input_files=True):
    with TRAIN_MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        source_rows = [r for r in csv.DictReader(stream) if r["split"] == "train"]
    # Match the runner's sorted WindowsPath order, including case handling.
    source_rows.sort(key=lambda r: Path(r["absolute_path"]))
    audit.require(len(source_rows) == 4380, "Training manifest count differs")
    records = []
    for index, row in enumerate(source_rows, 1):
        relative = row["relative_path"].removeprefix("train/")
        path = Path(row["absolute_path"]).resolve()
        label = int(row["class_id"])
        audit.check(relative.split("/")[0] == str(label), "Training label/path mismatch", path=relative)
        if verify_input_files:
            audit.require(path.is_file(), "Missing training input", path=str(path))
            audit.check(path.stat().st_size == int(row["size_bytes"]), "Training input size changed", path=relative)
            audit.check(sha(path) == row["sha256"], "Training input hash changed", path=relative)
        records.append({"filename": path.name, "path": str(path), "label": label,
                        "class_name": str(label), "index": index, "relative_path": relative,
                        "sha256": row["sha256"], "id": hashlib.sha256(relative.encode()).hexdigest()[:16]})
    root = PROJECT / "data/Aurora-tscam调整后/train"
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    if verify_input_files:
        actual = {str(p.resolve()) for p in root.rglob("*") if p.suffix.lower() in extensions}
        audit.check(actual == {r["path"] for r in records}, "Actual training input path set differs")
    audit.check({i: sum(r["label"] == i for r in records) for i in (0, 1)} == {0: 1922, 1: 2458},
                "Training class counts differ")
    audit.check(len({r["id"] for r in records}) == 4380, "Training IDs are not unique")
    selection = {}
    for label, count in ((1, 12), (0, 6)):
        group = [r for r in records if r["label"] == label]
        selection[str(label)] = [group[round(i * (len(group)-1) / (count-1))]["id"] for i in range(count)]
    return records, selection


def expected_config():
    return {
        "experiment": "Training-set localization visualization only", "training": False,
        "model": "serial spatial_channel PPCAM", "seed": 2026, "epoch": 96,
        "checkpoint": str(CHECKPOINT), "checkpoint_sha256": CHECKPOINT_SHA,
        "classes": ["0", "1"], "class_to_idx": {"0": 0, "1": 1},
        "input": "440x440 grayscale, bilinear, normalize(.5,.5), no augmentation",
        "class_strategy": "fixed", "target_class": 1, "classifier_gate": False,
        "threshold": .2, "connectivity": 8, "minimum_component_area": 1,
        "box_coordinates": "xyxy-exclusive; all components, no NMS/area filtering",
        "precision": "FP32", "batch_size": 1, "total": 4380,
        "has_box_annotations": False, "localization_F1": None,
        "normalization": "per-image per-map minmax after bilinear resize; not probability",
        "native_map_archive": "float32 native-resolution maps before resize/minmax",
        "heatmap_pngs": "8-bit visualization; candidates use unquantized float32 maps",
        "preview_selection": "12 positives and 6 negatives at evenly spaced filename-order positions; selected before inference",
        "source_hashes": {str(CODE / "map_evaluation.py"): MAP_SHA, str(FACTORY): FACTORY_SHA,
                          str(TRAIN_MANIFEST): TRAIN_MANIFEST_SHA},
        "runner_sha256": RUNNER_SHA, "gallery_source_sha256": GALLERY_SHA,
    }


def import_map_helpers():
    # The frozen module imports numpy/Pillow, but neither torch nor a model.
    spec = importlib.util.spec_from_file_location("gallery_audit_frozen_map", CODE / "map_evaluation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def legal_candidates(audit, boxes, size, identifier, name):
    import numpy as np
    audit.require(isinstance(boxes, list), "Candidate list malformed", id=identifier, map=name)
    ids = []
    for item in boxes:
        audit.require(isinstance(item, dict) and set(item) == {"component_id", "component_area_pixels", "box"},
                      "Candidate schema differs", id=identifier, map=name)
        component, area = item["component_id"], item["component_area_pixels"]
        valid_ints = type(component) is int and component >= 1 and type(area) is int and area >= 1
        audit.check(valid_ints, "Invalid component identity/area", id=identifier, map=name)
        value = np.asarray(item["box"], dtype=np.float64)
        audit.require(value.shape == (4,) and np.isfinite(value).all(), "Invalid candidate coordinates", id=identifier, map=name)
        x1, y1, x2, y2 = value
        audit.check(0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]
                    and np.equal(value, np.round(value)).all() and area <= (x2-x1)*(y2-y1),
                    "Candidate extent/area is invalid", id=identifier, map=name, box=item)
        ids.append(component)
    audit.check(len(ids) == len(set(ids)), "Duplicate component IDs", id=identifier, map=name)


def verify_image(audit, path, size, mode, fmt, identifier):
    from PIL import Image
    with Image.open(path) as image:
        audit.check(image.size == size and image.mode == mode and image.format == fmt,
                    "Image format/dimensions differ", id=identifier, file=str(path),
                    actual={"size": image.size, "mode": image.mode, "format": image.format})
        image.load()


def recompute_sample(audit, output, case, helpers):
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as functional
    identifier = case["id"]
    sample = {"id": identifier, "maps": {}, "method": "CPU torch bilinear align_corners=False -> frozen minmax/components"}
    with np.load(output / "native_maps" / (identifier + ".npz"), allow_pickle=False) as payload:
        for name in MAP_ORDER:
            native = payload[name]
            tensor = torch.from_numpy(native.copy())[None, None]
            value = functional.interpolate(tensor, size=(440, 440), mode="bilinear", align_corners=False)[0, 0].numpy()
            value = helpers.minmax_normalize(value)
            expected = np.uint8(np.clip(value, 0, 1) * 255)
            with Image.open(output / "heatmaps" / f"{identifier}_{name}.png") as image:
                actual = np.asarray(image, dtype=np.uint8).copy()
            difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
            # CPU/CUDA float32 interpolation may straddle a uint8 floor boundary.
            # Accept only +/-1 changes whose original float is within 5e-6 of
            # that boundary; arbitrary one-level changes are never accepted.
            scaled = value.astype(np.float64) * 255
            distance = np.maximum(np.maximum(actual.astype(float) - scaled, scaled - (actual.astype(float) + 1)), 0)
            exact = bool(np.array_equal(actual, expected))
            boundary_only = bool(difference.max() <= 1 and distance.max() <= 255 * 5e-6)
            audit.check(exact or boundary_only, "Recomputed heatmap PNG differs beyond float32 floor rounding", id=identifier, map=name)
            boxes = helpers.component_boxes(value, .2)
            boxes_equal = boxes == case["candidate_boxes_440"][name]
            audit.check(boxes_equal, "Recomputed connected-component candidates differ", id=identifier, map=name,
                        threshold_neighbor_pixels=int(np.count_nonzero(np.abs(value - .2) <= 5e-6)),
                        minimum_threshold_distance=float(np.min(np.abs(value - .2))))
            sample["maps"][name] = {"png_exact": exact, "png_different_pixels": int(np.count_nonzero(difference)),
                "png_max_u8_error": int(difference.max()), "png_boundary_only_roundoff": not exact and boundary_only,
                "png_max_interval_distance": float(distance.max()), "candidate_boxes_exact": boxes_equal}
    audit.samples.append(sample)


def sample_audit(output, audit):
    """Audit the 18 frozen preview cases while inference is still running."""
    import numpy as np
    for path, expected in {CHECKPOINT: CHECKPOINT_SHA, CODE / "map_evaluation.py": MAP_SHA,
        FACTORY: FACTORY_SHA, TRAIN_MANIFEST: TRAIN_MANIFEST_SHA, RUNNER: RUNNER_SHA, GALLERY: GALLERY_SHA}.items():
        audit.require(sha(path) == expected, "Protected source/checkpoint differs", path=str(path))
    records, selection = expected_inputs(audit, verify_input_files=False)
    audit.require(read_json(output / "input_manifest.json") == records, "Input manifest differs")
    audit.require(read_json(output / "preview_selection.json") == selection, "Frozen preview IDs differ")
    audit.require(read_json(output / "config.json") == expected_config(), "Frozen config differs")
    config_sha = sha(output / "config.json")
    helpers = import_map_helpers()
    lookup = {r["id"]: r for r in records}
    for identifier in selection["1"] + selection["0"]:
        record = lookup[identifier]
        case_path = output / "cases" / (identifier + ".json")
        audit.require(case_path.is_file(), "Frozen preview case not ready", id=identifier)
        case = read_json(case_path)
        audit.check(all(case[k] == record[k] for k in ("index", "id", "relative_path", "label"))
                    and case["input_path"] == record["path"] and case["input_sha256"] == record["sha256"]
                    and case["config_sha256"] == config_sha and sha(record["path"]) == record["sha256"],
                    "Preview identity/source/config differs", id=identifier)
        audit.check(case["selected_class"] == 1 and case["classifier_gate"] is False
                    and case["has_box_annotation"] is False and case["gt_boxes"] is None
                    and case["localization_F1"] is None, "Preview class/no-GT contract differs", id=identifier)
        audit.not_applicable += 2
        panel = f"cases/{identifier}.jpg"
        expected_files = {panel, f"native_maps/{identifier}.npz"} | {f"heatmaps/{identifier}_{m}.png" for m in MAP_ORDER}
        audit.require(set(case["output_sha256"]) == expected_files, "Preview output set differs", id=identifier)
        for relative, expected in case["output_sha256"].items():
            audit.check(audit.observe(output, output / relative) == expected, "Preview output hash differs", id=identifier, file=relative)
        audit.observe(output, case_path)
        verify_image(audit, output / panel, (1320, 1070), "RGB", "JPEG", identifier)
        with np.load(output / "native_maps" / (identifier + ".npz"), allow_pickle=False) as native:
            audit.require(set(native.files) == set(MAP_ORDER), "Preview NPZ map keys differ", id=identifier)
            for name in MAP_ORDER:
                value = native[name]
                audit.require(value.shape == (20, 20) and value.dtype == np.float32 and np.isfinite(value).all(),
                              "Preview native map malformed", id=identifier, map=name)
        for name in MAP_ORDER:
            verify_image(audit, output / f"heatmaps/{identifier}_{name}.png", (440, 440), "L", "PNG", identifier)
            legal_candidates(audit, case["candidate_boxes_440"][name], (440, 440), identifier, name)
        recompute_sample(audit, output, case, helpers)
    return {"scope": "18 preselected preview cases only; final full acceptance not attempted",
            "case_count": len(audit.samples), "input_manifest_identity_checked": True,
            "no_checkpoint_forward": True, "torch_device": "cpu"}


def full_audit(output, audit):
    import numpy as np
    from PIL import Image
    protected = {CHECKPOINT: CHECKPOINT_SHA, CODE / "map_evaluation.py": MAP_SHA, FACTORY: FACTORY_SHA,
                 TRAIN_MANIFEST: TRAIN_MANIFEST_SHA, RUNNER: RUNNER_SHA, GALLERY: GALLERY_SHA}
    for path, expected in protected.items():
        audit.require(sha(path) == expected, "Protected checkpoint/source/manifest differs", path=str(path))
    records, selection = expected_inputs(audit)
    audit.require(read_json(output / "input_manifest.json") == records, "Output input_manifest differs from exact training records")
    audit.require(read_json(output / "preview_selection.json") == selection, "Pre-inference preview IDs differ")
    config_path = output / "config.json"
    audit.require(read_json(config_path) == expected_config(), "Frozen gallery configuration differs")
    config_sha = sha(config_path)
    report = read_json(output / "checkpoint_load.json")
    expected_load = {"checkpoint": str(CHECKPOINT.resolve()), "checkpoint_sha256": CHECKPOINT_SHA, "strict": True,
        "model_type": "p2", "classes": ["0", "1"], "source": str(FACTORY.resolve()), "source_sha256": FACTORY_SHA,
        "state_key": "model", "state_key_count": 152, "checkpoint_variant": "spatial_channel", "localization_source_factory": True}
    audit.check(report == expected_load, "Checkpoint load report differs")
    completion = read_json(output / "completion.json")
    audit.check(completion == read_json(output / "run_status.json"), "Completion and final status differ")
    for key, value in {"status": "complete", "total": 4380, "completed": 4380, "seed": 2026, "epoch": 96,
                       "threshold": .2, "has_box_annotations": False, "integrity": "passed",
                       "class_counts": {"0": 1922, "1": 2458}, "model": "serial spatial_channel PPCAM",
                       "no_localization_metrics_without_box_annotations": True}.items():
        audit.check(completion.get(key) == value, "Completion contract differs", field=key)
    audit.check(type(completion.get("pid")) is int and completion["pid"] > 0
                and isinstance(completion.get("elapsed_seconds"), (float, int))
                and math.isfinite(completion["elapsed_seconds"]) and completion["elapsed_seconds"] >= 0,
                "Completion process/timing metadata malformed")

    ids = {r["id"] for r in records}
    expected_files = {
        "cases_json": {f"{i}.json" for i in ids}, "cases_jpeg": {f"{i}.jpg" for i in ids},
        "heatmaps": {f"{i}_{m}.png" for i in ids for m in MAP_ORDER}, "native_maps": {f"{i}.npz" for i in ids}}
    for key, directory, pattern in (("cases_json", "cases", "*.json"), ("cases_jpeg", "cases", "*.jpg"),
                                    ("heatmaps", "heatmaps", "*.png"), ("native_maps", "native_maps", "*.npz")):
        audit.require({p.name for p in (output / directory).glob(pattern)} == expected_files[key],
                      "Output file set incomplete or contains extras", category=key)
    for directory, expected in {
        "cases": expected_files["cases_json"] | expected_files["cases_jpeg"],
        "heatmaps": expected_files["heatmaps"], "native_maps": expected_files["native_maps"],
        "previews": {"train_label_0_overview.jpg", "train_label_1_overview.jpg"},
    }.items():
        audit.check({p.relative_to(output / directory).as_posix() for p in (output / directory).rglob("*") if p.is_file()} == expected,
                    "Unexpected/orphan files in artifact directory", directory=directory)
    audit.check(not any(p for p in output.rglob("*") if p.is_file() and ".tmp" in p.name), "Temporary/incomplete output files remain")
    helpers = import_map_helpers()
    selected = set(selection["0"] + selection["1"])
    for label in (0, 1):
        selected.update(r["id"] for r in [r for r in records if r["label"] == label][-3:])
    cases = []
    expected_case_keys = {"index", "id", "relative_path", "label", "pred_cls", "p_vortex", "logits",
        "class_probabilities", "input_path", "input_sha256", "config_sha256", "original_size", "evaluation_size",
        "selected_class", "classifier_gate", "has_box_annotation", "gt_boxes", "localization_F1",
        "candidate_boxes_440", "boxes_original_xyxy_exclusive", "box_count", "panel_path", "output_sha256"}
    for number, record in enumerate(records, 1):
        identifier = record["id"]
        case_path = output / "cases" / (identifier + ".json")
        case = read_json(case_path)
        audit.require(set(case) == expected_case_keys, "Case JSON schema differs", id=identifier)
        for key in ("index", "id", "relative_path", "label"):
            audit.check(case[key] == record[key], "Case identity/label mismatch", id=identifier, field=key)
        audit.check(type(case["index"]) is int and type(case["label"]) is int and type(case["box_count"]) is int,
                    "Case integer field types differ", id=identifier)
        audit.check(case["input_path"] == record["path"] and case["input_sha256"] == record["sha256"]
                    and case["config_sha256"] == config_sha, "Case binding differs", id=identifier)
        audit.check(type(case["selected_class"]) is int and case["selected_class"] == 1 and case["classifier_gate"] is False
                    and case["has_box_annotation"] is False and case["gt_boxes"] is None
                    and case["localization_F1"] is None, "Case fixed-class/no-GT contract differs", id=identifier)
        audit.not_applicable += 2  # GT boxes and localization F1 are deliberately null, not NaN.
        audit.check(case["evaluation_size"] == [440, 440], "Case evaluation size differs", id=identifier)
        with Image.open(record["path"]) as image:
            audit.check(case["original_size"] == list(image.size), "Original image size differs", id=identifier)
        original = case["original_size"]
        audit.require(isinstance(original, list) and len(original) == 2 and all(type(v) is int and v > 0 for v in original),
                      "Malformed original dimensions", id=identifier)
        logits = np.asarray(case["logits"], dtype=np.float64)
        probability = np.asarray(case["class_probabilities"], dtype=np.float64)
        audit.require(logits.shape == (2,) and np.isfinite(logits).all() and probability.shape == (2,)
                      and np.isfinite(probability).all(), "Non-finite/malformed classification output", id=identifier)
        softmax = np.exp(logits - logits.max()); softmax /= softmax.sum()
        audit.check(np.all((probability >= 0) & (probability <= 1)) and np.isclose(probability.sum(), 1, atol=5e-6, rtol=0)
                    and np.allclose(probability, softmax, atol=5e-6, rtol=0), "Probability/softmax mismatch", id=identifier)
        audit.check(type(case["pred_cls"]) is int and case["pred_cls"] in (0, 1)
                    and case["pred_cls"] == int(logits.argmax())
                    and probability.max() - probability[case["pred_cls"]] <= 1e-7
                    and math.isfinite(case["p_vortex"]) and case["p_vortex"] == probability[1], "Class prediction or vortex probability differs", id=identifier)
        audit.require(set(case["candidate_boxes_440"]) == set(MAP_ORDER)
                      and set(case["boxes_original_xyxy_exclusive"]) == set(MAP_ORDER), "Missing four-map candidates", id=identifier)
        for name in MAP_ORDER:
            boxes = case["candidate_boxes_440"][name]
            legal_candidates(audit, boxes, (440, 440), identifier, name)
            scaled = helpers.scale_boxes([b["box"] for b in boxes], (440, 440), original)
            audit.check(case["boxes_original_xyxy_exclusive"][name] == scaled, "Original-coordinate scaling differs", id=identifier, map=name)
        audit.check(case["box_count"] == len(case["candidate_boxes_440"][MAP_ORDER[3]]), "PPCAM box count differs", id=identifier)
        panel = f"cases/{identifier}.jpg"
        required_outputs = {panel, f"native_maps/{identifier}.npz"} | {f"heatmaps/{identifier}_{m}.png" for m in MAP_ORDER}
        audit.require(case["panel_path"] == panel and set(case["output_sha256"]) == required_outputs,
                      "Case output path set differs", id=identifier)
        for relative, expected in case["output_sha256"].items():
            audit.check(audit.observe(output, output / relative) == expected, "Output hash mismatch", id=identifier, file=relative)
        audit.observe(output, case_path)
        verify_image(audit, output / panel, (1320, 1070), "RGB", "JPEG", identifier)
        for name in MAP_ORDER:
            verify_image(audit, output / f"heatmaps/{identifier}_{name}.png", (440, 440), "L", "PNG", identifier)
        with np.load(output / "native_maps" / (identifier + ".npz"), allow_pickle=False) as native:
            audit.require(set(native.files) == set(MAP_ORDER), "NPZ map keys differ", id=identifier)
            for name in MAP_ORDER:
                value = native[name]
                audit.check(value.shape == (20, 20) and value.dtype == np.dtype("float32")
                            and np.isfinite(value).all() and bool((value >= 0).all()), "Native map shape/dtype/finite/ReLU contract differs", id=identifier, map=name)
            audit.check(np.allclose(native[MAP_ORDER[3]], native[MAP_ORDER[0]] * native[MAP_ORDER[2]], atol=1e-7, rtol=1e-6),
                        "Native PPCAM is inconsistent with nonnegative SAF times PSA", id=identifier)
        if identifier in selected:
            recompute_sample(audit, output, case, helpers)
        cases.append(case)
        if number % 500 == 0 or number == len(records):
            print(json.dumps({"event": "audit_progress", "cases": number, "errors": len(audit.errors)}), flush=True)

    rows = [{key: c[key] for key in SUMMARY_KEYS} for c in cases]
    audit.check(read_json(output / "samples.json") == rows, "Samples table differs from all cases")
    with (output / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    audit.check(len(table) == 4380 and all(set(r) == set(SUMMARY_KEYS) for r in table), "Predictions CSV schema/count differs")
    for actual, expected in zip(table, rows):
        for key in SUMMARY_KEYS:
            value = float(actual[key]) if key == "p_vortex" else int(actual[key]) if key in {"index", "label", "pred_cls", "box_count"} else actual[key]
            audit.check(value == expected[key], "Predictions CSV/case mismatch", id=expected["id"], field=key)
    audit.check(completion["classification_correct"] == sum(c["label"] == c["pred_cls"] for c in cases), "Completion classification count differs")
    html = (output / "index.html").read_text(encoding="utf-8")
    def embedded(name):
        match = re.search(r'<script type="application/json" id="' + name + r'">(.*?)</script>', html, re.S)
        audit.require(match is not None, "Missing gallery embedded JSON", field=name)
        return json.loads(match.group(1))
    html_rows = embedded("recordsData")
    audit.check(len(html_rows) == 4380 and [{k: r[k] for k in SUMMARY_KEYS} for r in html_rows] == rows,
                "Gallery embedded records differ")
    audit.check(embedded("metadataData") == completion, "Gallery embedded metadata differs")
    gallery_spec = importlib.util.spec_from_file_location("gallery_audit_frozen_html", GALLERY)
    gallery_module = importlib.util.module_from_spec(gallery_spec)
    gallery_spec.loader.exec_module(gallery_module)
    html_expected_rows = [{**r, "panel_url": quote(r["panel_path"], safe="/-._~")} for r in rows]
    expected_html = gallery_module._HTML.replace("__RECORDS_JSON__", gallery_module._script_json(html_expected_rows)).replace(
        "__METADATA_JSON__", gallery_module._script_json(completion))
    audit.check(html == expected_html, "Gallery document differs from frozen template and independently validated records")
    audit.check(len(audit.samples) == len(selected), "Fixed recomputation sample coverage differs")
    for label, count in (("1", 12), ("0", 6)):
        path = output / "previews" / f"train_label_{label}_overview.jpg"
        verify_image(audit, path, (1320, 48 + math.ceil(count / 2) * 260), "RGB", "JPEG", "overview_" + label)
    # Hash every remaining metadata/gallery/overview/log artifact as a point-in-
    # time inventory. run.lock has no numerical content and may remain open.
    for path in output.rglob("*"):
        if path.is_file() and path.name != "run.lock":
            audit.observe(output, path)
    for path, expected in protected.items():
        audit.check(sha(path) == expected, "Protected source/input/checkpoint changed during audit", path=str(path))
    audit.check(read_json(output / "completion.json") == completion and sha(config_path) == config_sha,
                "Completion/config changed during audit")
    return {"case_count": len(cases), "jpeg_panels": 4380, "grayscale_heatmaps": 17520,
        "native_map_archives": 4380, "recomputed_cases": len(audit.samples), "class_counts": {"0": 1922, "1": 2458},
        "classification_correct": completion["classification_correct"], "config_sha256": config_sha,
        "no_checkpoint_forward": True, "torch_device": "cpu", "threshold": .2,
        "candidate_validation": "All boxes legal/scaled; semantic interpolation/components recomputed on the fixed 22-case sample",
        "gt_and_localization_f1": "not applicable: absent box annotation; explicitly null"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, help="Optional report path within this project's C: review directory")
    parser.add_argument("--sample-only", action="store_true", help="Audit only the 18 fixed previews during a running job")
    args = parser.parse_args()
    # Set before the first torch import, making CPU-only intent explicit.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    output = args.output_root.resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report_path = (args.report or ROOT / "review" / f"gallery_acceptance_{stamp}.json").resolve()
    review = (ROOT / "review").resolve()
    if review not in report_path.parents:
        raise ValueError("Audit reports must stay within " + str(review))
    audit = Audit()
    result = {"auditor": str(Path(__file__).resolve()), "auditor_sha256": sha(__file__),
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "output_root": str(output),
              "read_only_output": True, "gpu_used": False}
    exit_code = 0
    try:
        completion = output / "completion.json"
        if args.sample_only:
            result["summary"] = sample_audit(output, audit)
            result["status"] = "sample_passed" if not audit.errors else "failed"
            exit_code = int(bool(audit.errors))
        elif not completion.exists() or read_json(completion).get("status") != "complete":
            result.update(status="pending", reason="No complete completion.json; full audit was not started")
        else:
            result["summary"] = full_audit(output, audit)
            result["status"] = "passed" if not audit.errors else "failed"
            exit_code = int(bool(audit.errors))
    except Exception as error:
        result.update(status="failed", exception=str(error), traceback=traceback.format_exc())
        exit_code = 1
    result.update(checks=audit.checks, errors=audit.errors, error_count=len(audit.errors),
                  not_applicable_nulls=audit.not_applicable, recomputation_samples=audit.samples,
                  output_file_sha256=audit.output_sha256,
                  tolerances={"softmax_absolute": 5e-6, "png_boundary_float32_only": 5e-6,
                              "candidate_boxes": "exact after frozen CPU component extraction"})
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(report_path)
    print(json.dumps({"event": "gallery_audit", "status": result["status"], "checks": audit.checks,
                      "errors": len(audit.errors), "report": str(report_path)}, ensure_ascii=True), flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
