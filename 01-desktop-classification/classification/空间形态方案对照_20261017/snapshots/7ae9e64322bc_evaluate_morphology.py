"""Frozen four-map morphology evaluation; importing does not initialize CUDA.

All 39 historical localization images have already been inspected. The date
folds are internal development/confirmation diagnostics, never a blind test.
The AI-selected 40 negative images are a separate shared guardrail.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import uuid

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

MAP_ORDER = ("M0_SAF_only", "M1_SA_x_SAF", "M2_PSA_only", "M3_PSA_x_SAF")
GATES = ("ungated", "classifier_gated")
FOLDS = ("development", "confirmation", "all")
MECHANISM_STRENGTHS = {"mechanism_alpha_0": 0.0, "mechanism_alpha_0p0": 0.0,
                       "mechanism_alpha_0p25": 0.25, "mechanism_alpha_0p5": 0.5,
                       "mechanism_alpha_0p75": 0.75}
IMAGE_SIZE = 440
PROTOCOL = dict(class_index=1, normalization="per-image per-map minmax after bilinear resize",
                heatmap_threshold=0.2, threshold_comparison=">=", connectivity=8,
                minimum_component_area=1, components="all", iou_threshold=0.5,
                iou_comparison=">", box_coordinates="continuous xyxy-exclusive; no +1",
                matching="max-cardinality, then max-total-IoU, then deterministic tie",
                primary="fixed vortex class 1, no classification gate",
                secondary="same fixed-class map; empty predictions if predicted class != 1")
MAP_SOURCE_SHA = "960a293f97fd6f5f6269d2534a7fef61249e433ad2cacbf434a7e75f860eaed5"
MATCHER_SOURCE_SHA = "60d13fcb274361e9e0a4d25d12a272d31f9bfb85963f27d88928e8cc2407bd9b"
GT_SOURCE_SHA = "35a68ba6b0d642d869a579427247672412d5c7fcef71abe4ca7a9a1ccaa842c4"
NEGATIVE_MANIFEST_SHA = "719fd6517d5a77867d3b9e8a0e67cad9886300d6c32ec2cd3c1e4c826c2cfd85"
HISTORICAL_LOC_CONFIG_SHA = "ac914ffb0ee5b6ffbfa9bfcac9a6ae4d1044b57208001bdec2f2c73e4d28d8f1"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def value_sha(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _replace(temporary, destination):
    """Retry transient Windows sharing violations; retain failed temporary files."""
    for attempt in range(8):
        try:
            os.replace(temporary, destination)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))


def write_json(path, value):
    require_finite(value)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    _replace(temporary, path)


def _json_bytes(value):
    require_finite(value)
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _bytes_sha(value):
    return hashlib.sha256(value).hexdigest()


def recover_transaction(directory, binding, fault_hook=None):
    """Finish only a signed, identity-bound, fully verifiable pending commit.

    A published target must equal its recorded old or new SHA. Every remaining
    staged payload is checked before any further target is changed. Unknown or
    damaged files are retained and rejected; there is no orphan deletion path.
    """
    directory = Path(directory).resolve()
    pending = directory / ".transactions/pending.json"
    if not pending.exists():
        return False
    journal = read_json(pending)
    body = journal.get("body")
    if not isinstance(body, dict) or journal.get("body_sha256") != value_sha(body):
        raise RuntimeError("Pending transaction journal SHA256 mismatch")
    if body.get("format") != "morphology-cache-transaction-v1" or body.get("identity_sha256") != binding:
        raise RuntimeError("Pending transaction identity mismatch")
    transaction_id = body.get("transaction_id", "")
    if not re.fullmatch(r"[0-9a-f]{32}", transaction_id):
        raise RuntimeError("Invalid transaction ID")
    staging = directory / ".transactions/staging" / transaction_id
    entries = body.get("entries", [])
    if not entries or len({row.get("target") for row in entries}) != len(entries):
        raise RuntimeError("Invalid transaction target coverage")
    checked = []
    for position, row in enumerate(entries):
        target = assert_inside(directory, row["target"])
        staged = assert_inside(staging, row["staged"])
        if target.is_relative_to(directory / ".transactions") or staged != staging / (str(position) + ".payload"):
            raise RuntimeError("Invalid transaction payload path")
        expected, previous = row.get("sha256"), row.get("previous_sha256")
        if not re.fullmatch(r"[0-9a-f]{64}", str(expected)) or (previous is not None and not re.fullmatch(r"[0-9a-f]{64}", str(previous))):
            raise RuntimeError("Invalid transaction payload SHA256")
        present = sha(target) if target.exists() else None
        if present not in {expected, previous}:
            raise RuntimeError("Pending transaction target SHA256 mismatch; preserve files")
        if staged.exists() and sha(staged) != expected:
            raise RuntimeError("Pending transaction staged SHA256 mismatch; preserve files")
        if present != expected and not staged.exists():
            raise RuntimeError("Pending transaction payload missing; preserve files")
        checked.append((target, staged, expected))
    for position, (target, staged, expected) in enumerate(checked):
        if not target.exists() or sha(target) != expected:
            target.parent.mkdir(parents=True, exist_ok=True)
            _replace(staged, target)
        if fault_hook is not None:
            fault_hook("after_publish:" + str(position))
    committed = directory / ".transactions/committed" / (transaction_id + ".json")
    committed.parent.mkdir(parents=True, exist_ok=True)
    if committed.exists() and sha(committed) != sha(pending):
        raise RuntimeError("Committed transaction journal collision")
    if fault_hook is not None:
        fault_hook("before_archive")
    _replace(pending, committed)
    return True


def commit_files(directory, binding, payloads, fault_hook=None):
    """Stage all bytes, publish the signed intent, then publish each target.

    The journal is durable before any output is replaced. A process interrupted
    after a replace can resume from its exact new hashes without recomputation.
    Staging left before journal publication is preserved and has no authority.
    """
    directory = Path(directory).resolve()
    recover_transaction(directory, binding)
    transaction_id = uuid.uuid4().hex
    staging = directory / ".transactions/staging" / transaction_id
    staging.mkdir(parents=True, exist_ok=False)
    entries = []
    for position, (path, value) in enumerate(payloads.items()):
        target = assert_inside(directory, path)
        if target.is_relative_to(directory / ".transactions") or not isinstance(value, bytes):
            raise ValueError("Transaction targets must contain bytes outside control files")
        staged = staging / (str(position) + ".payload")
        with staged.open("xb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        entries.append(dict(target=str(target), staged=str(staged), sha256=_bytes_sha(value),
                            previous_sha256=sha(target) if target.exists() else None))
    body = dict(format="morphology-cache-transaction-v1", transaction_id=transaction_id,
                identity_sha256=binding, entries=entries)
    pending = directory / ".transactions/pending.json"
    freeze(pending, dict(body=body, body_sha256=value_sha(body)))
    if fault_hook is not None:
        fault_hook("after_journal")
    recover_transaction(directory, binding, fault_hook)


def freeze(path, value):
    value = json.loads(canonical(value))
    if Path(path).exists():
        if read_json(path) != value:
            raise RuntimeError("Evaluation identity/output changed; preserve prior output: " + str(path))
    else:
        write_json(path, value)


def write_csv(path, rows):
    rows = list(rows)
    require_finite(rows)
    if not rows:
        raise ValueError("Refusing empty CSV")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: canonical(value) if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})
    if path.exists():
        if path.read_bytes() != temporary.read_bytes():
            raise RuntimeError("Evaluation table changed; preserve prior output: " + str(path))
        temporary.unlink()
    else:
        _replace(temporary, path)


def assert_inside(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("Output must stay in the new experiment directory")
    return path


def require_finite(value, location="root"):
    if isinstance(value, dict):
        for key, child in value.items():
            require_finite(child, location + "." + str(key))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            require_finite(child, location + "[" + str(index) + "]")
    elif isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        raise ValueError("Non-finite result at " + location)
    elif isinstance(value, np.ndarray) and (not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all()):
        raise ValueError("Non-finite/non-numeric array at " + location)


def import_file(path, name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_legacy(project):
    code = Path(project) / "补充实验_任务1_2_4_5" / "code"
    source = code / "map_evaluation.py"
    matcher_source = Path(project) / "codex/experiments/pilot_39/code/localization_protocol.py"
    if sha(source) != MAP_SOURCE_SHA or sha(matcher_source) != MATCHER_SOURCE_SHA:
        raise RuntimeError("Frozen map evaluator or exact matcher changed")
    if str(code) not in sys.path:
        sys.path.append(str(code))
    old = import_file(source, "morphology_frozen_map_evaluation")
    if tuple(old.MAP_ORDER) != MAP_ORDER:
        raise RuntimeError("Frozen map order changed")
    return old, old.load_protocol(project)


def case_id(record):
    return hashlib.sha256(str(Path(record["path"]).resolve()).encode("utf-8")).hexdigest()[:16]


def uniform_cases(records, count=6):
    ordered = sorted(records, key=lambda row: str(Path(row["path"]).resolve()).casefold())
    if count < 1 or len(ordered) < count:
        raise ValueError("Not enough records for the preregistered plate")
    indices = [round(index * (len(ordered) - 1) / (count - 1)) if count > 1 else 0
               for index in range(count)]
    if len(set(indices)) != count:
        raise ValueError("Nonunique preregistered indices")
    return [ordered[index] for index in indices]


def make_folds(records):
    entries = []
    for row in records:
        match = re.search(r"(?<!\d)(20\d{6})(?!\d)", row["filename"])
        if not match:
            # Aurora source filenames put the date at the beginning followed by time.
            match = re.match(r"(20\d{6})", row["filename"])
        if not match:
            raise ValueError("No YYYYMMDD date in localization filename: " + row["filename"])
        entries.append(dict(case_id=case_id(row), filename=row["filename"],
                            path=str(Path(row["path"]).resolve()), date=match.group(1),
                            sha256=sha(row["path"]), box_count=len(row.get("boxes", []))))
    dates = sorted({row["date"] for row in entries})
    for row in entries:
        row["date_index"] = dates.index(row["date"])
        row["fold"] = "confirmation" if row["date_index"] % 3 == 2 else "development"
    result = dict(rule="sort unique YYYYMMDD ascending; zero-based date_index % 3 == 2 -> confirmation; others -> development",
                  development_ids=[r["case_id"] for r in entries if r["fold"] == "development"],
                  confirmation_ids=[r["case_id"] for r in entries if r["fold"] == "confirmation"],
                  dates=dates, per_image=entries,
                  warning="All 39 historical images previously observed; internal diagnostic, not independent blind testing",
                  negative_policy="40 AI-selected image-level negatives are a shared guardrail; never pooled into the original 45-box F1")
    validate_folds(result, [case_id(row) for row in records])
    return result


def validate_folds(folds, identifiers):
    development, confirmation = folds["development_ids"], folds["confirmation_ids"]
    if len(development) != len(set(development)) or len(confirmation) != len(set(confirmation)):
        raise RuntimeError("Duplicate fold IDs")
    if set(development) & set(confirmation) or set(development) | set(confirmation) != set(identifiers):
        raise RuntimeError("Fold overlap or incomplete localization coverage")
    entries = folds.get("per_image", [])
    if entries:
        if {row["case_id"] for row in entries} != set(identifiers) or len(entries) != len(identifiers):
            raise RuntimeError("Fold per-image table coverage changed")
        for row in entries:
            expected = "confirmation" if int(row["date_index"]) % 3 == 2 else "development"
            if row["fold"] != expected or row["case_id"] not in folds[expected + "_ids"]:
                raise RuntimeError("Date-group fold assignment changed")


def input_records(project, old, config):
    supplement = Path(project) / "补充实验_任务1_2_4_5"
    old_protocol_path = supplement / "protocol.json"
    previous = read_json(old_protocol_path)
    validation = old.imagefolder_records(Path(previous["classification_data_root"]) / "val", ["0", "1"])
    gt_path = Path(project) / "data/Aurora/box.txt"
    negative_path = supplement / "labels/strong_arc_negatives.csv"
    if sha(gt_path) != GT_SOURCE_SHA or sha(negative_path) != NEGATIVE_MANIFEST_SHA:
        raise RuntimeError("Frozen accepted localization GT or negative manifest changed")
    localization = old.parse_box_file(gt_path, Path(project) / "data/Aurora/loc_test")
    with negative_path.open(encoding="utf-8-sig", newline="") as handle:
        selected = list(csv.DictReader(handle))
    negative_paths = {row["path"] for row in validation if int(row["label"]) == 0}
    negatives = []
    for row in selected:
        path = str(Path(row["path"]).resolve())
        if row.get("selected_for_evaluation", "").lower() != "true" or int(row["class_label"]) != 0 or path not in negative_paths:
            raise RuntimeError("Frozen negative record is no longer eligible")
        negatives.append(dict(path=path, filename=row["filename"], label=0, boxes=[], review_type=row["review_type"]))
    if len(validation) != 1095 or int(config.get("validation_samples", 1095)) != 1095:
        raise RuntimeError("Expected unchanged 1095-image classification validation")
    if len(localization) != 39 or sum(len(row["boxes"]) for row in localization) != 45 or len(negatives) != 40:
        raise RuntimeError("Frozen 39-image/45-box/40-negative diagnostic changed")
    historical_path = Path(previous["results_root"]) / "new_models/trained_spatial_channel_seed_2026/localization_fixed_vortex/config.json"
    if sha(historical_path) != HISTORICAL_LOC_CONFIG_SHA:
        raise RuntimeError("Accepted historical input binding changed")
    historical = read_json(historical_path)
    if historical["checkpoint"]["checkpoint_sha256"] != config["source_checkpoint_sha256"]:
        raise RuntimeError("Historical localization uses a different source checkpoint")
    known = {row["id"]: row for row in historical["input_manifest"]}
    if len(known) != 39 or set(known) != {case_id(row) for row in localization}:
        raise RuntimeError("Historical localization input IDs changed")
    for row in localization:
        expected = known[case_id(row)]
        if row["path"] != expected["path"] or row["boxes"] != expected["boxes"] or sha(row["path"]) != expected["sha256"]:
            raise RuntimeError("Localization pixels or GT differ from accepted history")
    for group in (validation, localization, negatives):
        if len({case_id(row) for row in group}) != len(group):
            raise RuntimeError("Duplicate evaluation case IDs")
    signatures = {str(path.resolve()): sha(path) for path in (old_protocol_path, gt_path, negative_path, historical_path)}
    return validation, localization, negatives, signatures


def verify_signatures(signatures):
    for path, expected in signatures.items():
        if sha(path) != expected:
            raise RuntimeError("Bound file changed during evaluation: " + path)


def _verify_validation_training(root, manifest, config):
    path = root / "results/input_manifest.csv"
    if not path.exists():
        raise RuntimeError("Root preflight must freeze results/input_manifest.csv before evaluation")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        trained = list(csv.DictReader(handle))
    serialized = [{key: int(row[key]) if key in {"class_id", "size_bytes"} else row[key]
                   for key in ("split", "class_id", "relative_path", "size_bytes", "sha256")} for row in trained]
    digest = hashlib.sha256(json.dumps(serialized, sort_keys=True).encode()).hexdigest()
    expected = config.get("expected_data_sha256")
    if expected is not None and digest != expected:
        raise RuntimeError("Frozen training/validation manifest digest changed")
    original = {str(Path(row["absolute_path"]).resolve()): row for row in trained if row["split"] == "val"}
    current = {row["path"]: row for row in manifest if row["group"] == "classification"}
    if len(original) != 1095 or original.keys() != current.keys():
        raise RuntimeError("Evaluation validation paths differ from frozen training split")
    for name, row in current.items():
        saved = original[name]
        if row["sha256"] != saved["sha256"] or row["bytes"] != int(saved["size_bytes"]) or row["label"] != int(saved["class_id"]):
            raise RuntimeError("Validation pixel/label mismatch: " + name)
    return path, digest


def prepare_inputs(root):
    root = Path(root).resolve()
    if root != Path(__file__).resolve().parents[1]:
        raise ValueError("Evaluator must use its independent experiment root")
    config = read_json(root / "config.json")
    old, _matcher = load_legacy(root.parent)
    validation, localization, negatives, signatures = input_records(root.parent, old, config)
    groups = dict(classification=validation, localization=localization, strong_arc_negatives=negatives)
    manifest = [dict(group=group, id=case_id(row), path=str(Path(row["path"]).resolve()),
                     sha256=sha(row["path"]), bytes=Path(row["path"]).stat().st_size,
                     label=row.get("label"), boxes=row.get("boxes"))
                for group, records in groups.items() for row in records]
    training_path, data_digest = _verify_validation_training(root, manifest, config)
    folds = make_folds(localization)
    counts = {fold: (len(folds[fold + "_ids"]), sum(row["box_count"] for row in folds["per_image"] if row["fold"] == fold))
              for fold in FOLDS[:2]}
    if counts != {"development": (27, 32), "confirmation": (12, 13)}:
        raise RuntimeError("Preregistered date fold counts changed: " + repr(counts))
    paths = dict(input_manifest=str(assert_inside(root, root / "results/evaluation/input_manifest.json")),
                 folds=str(assert_inside(root, root / "protocol/folds.json")),
                 protocol=str(assert_inside(root, root / "protocol/protocol.json")),
                 preregistered_cases=str(assert_inside(root, root / "results/evaluation/preregistered_cases.json")))
    freeze(paths["input_manifest"], manifest)
    freeze(paths["folds"], folds)
    freeze(paths["preregistered_cases"], dict(selection="six uniform indices in absolute source path order; frozen before inference",
         selected_ids=[case_id(row) for row in uniform_cases(localization)], records=uniform_cases(localization)))
    freeze(paths["protocol"], dict(protocol=PROTOCOL, folds_sha256=sha(paths["folds"]),
           input_manifest_sha256=sha(paths["input_manifest"]), training_manifest_sha256=sha(training_path),
           data_sha256=data_digest, source_checkpoint=str(Path(config["source_checkpoint"]).resolve()),
           source_checkpoint_sha256=config["source_checkpoint_sha256"], classification_count=1095,
           localization_count=39, localization_box_count=45, negative_count=40,
           primary_map=MAP_ORDER[-1], primary_gate="ungated", primary_checkpoint="final epoch 12",
           scope="Previously observed historical 39-image internal diagnostic; no fresh blind or external validation",
           negative_scope="AI-selected image-level negatives, not expert spatial annotations; separate from 45-box F1"))
    for item in manifest:
        signatures[item["path"]] = item["sha256"]
    for path in (root / "config.json", training_path, *(Path(value) for value in paths.values())):
        signatures[str(path.resolve())] = sha(path)
    return dict(validation=validation, localization=localization, negatives=negatives,
                signatures=signatures, input_manifest=manifest, folds=folds, paths=paths, data_sha256=data_digest)


make_source_inputs = prepare_inputs
prepare_protocol = prepare_inputs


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
    return dict(tp=0, fp=0, fn=int(gt_count), prediction_count=0, gt_count=int(gt_count), precision=0.0, recall=0.0, f1=0.0)


def negative_summary(rows):
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Empty or duplicate negative rows")
    count = sum(int(row["prediction_count"]) for row in rows)
    return dict(image_count=len(rows), gt_count=0, localization_f1=None, localization_recall=None,
                f1=None, recall=None, candidate_count=count, fp=count, fp_per_image=count / len(rows),
                empty_prediction_rate=sum(int(row["prediction_count"]) == 0 for row in rows) / len(rows),
                classifier_false_positive_count=sum(int(row["pred_cls"]) == 1 for row in rows),
                classifier_fpr=sum(int(row["pred_cls"]) == 1 for row in rows) / len(rows),
                mean_vortex_probability=float(np.mean([row["vortex_probability"] for row in rows])),
                scope="40 AI-selected image-level negative images; not expert spatial annotations; separate shared guardrail")


def _decision(logits):
    logits = np.asarray(logits, dtype=np.float32)
    if logits.shape != (2,) or not np.isfinite(logits).all():
        raise RuntimeError("Expected finite two-class logits")
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    return int(logits.argmax()), probabilities


def classify(model, records, directory, old, device, identity, batch_size=2, fault_hook=None):
    import torch
    directory = Path(directory)
    freeze(directory / "identity.json", identity)
    binding = value_sha(identity)
    recover_transaction(directory, binding)
    target = directory / "predictions.json"
    seal = directory / "predictions_sha256.json"
    if target.exists() and (not seal.exists() or read_json(seal).get("sha256") != sha(target)):
        raise RuntimeError("Cached classification SHA256 mismatch")
    saved = read_json(target) if target.exists() else []
    known = {row["id"]: row for row in saved}
    originals = {case_id(row): row for row in records}
    if len(known) != len(saved) or not set(known).issubset(originals):
        raise RuntimeError("Unknown or duplicate cached classification IDs")
    for identifier, row in known.items():
        source = originals[identifier]
        pred, probabilities = _decision(row["logits"])
        if (row["path"] != source["path"] or row["input_sha256"] != sha(source["path"])
                or int(row["label"]) != int(source["label"]) or pred != row["pred_cls"]
                or int(row["correct"]) != int(pred == int(row["label"]))
                or not np.allclose(row["probabilities"], probabilities, rtol=1e-6, atol=1e-7)
                or abs(float(row["vortex_probability"]) - float(probabilities[1])) > 1e-7):
            raise RuntimeError("Cached classification source/decision mismatch")
    pending = [row for row in records if case_id(row) not in known]
    for start in range(0, len(pending), batch_size):
        group = pending[start:start + batch_size]
        tensor = old.pixels_to_tensor(np.stack([old.load_grayscale(row["path"], IMAGE_SIZE)[0] for row in group])).to(device)
        with torch.inference_mode():
            logits = model.forward_logits(tensor) if hasattr(model, "forward_logits") else model.forward_bundle(tensor, return_maps=False)["logits"]
            if tuple(logits.shape) != (len(group), 2) or not bool(torch.isfinite(logits).all()):
                raise RuntimeError("Invalid classification logits")
            output = logits.float().cpu().numpy()
        for row, logit in zip(group, output):
            pred, probabilities = _decision(logit)
            known[case_id(row)] = dict(id=case_id(row), filename=row["filename"], path=row["path"], input_sha256=sha(row["path"]),
                label=int(row["label"]), pred_cls=pred, correct=int(pred == int(row["label"])), logits=logit.tolist(),
                probabilities=probabilities.tolist(), vortex_probability=float(probabilities[1]))
        prediction_bytes = _json_bytes([known[case_id(row)] for row in records if case_id(row) in known])
        commit_files(directory, binding, {target: prediction_bytes, seal: _json_bytes(dict(sha256=_bytes_sha(prediction_bytes)))}, fault_hook)
        if start % 100 == 0 or start + batch_size >= len(pending):
            print(f"{identity['name']} classification {min(start + batch_size, len(pending))}/{len(pending)}", flush=True)
    rows = [known[case_id(row)] for row in records]
    summary = classification_summary(rows)
    freeze(directory / "summary.json", summary)
    write_csv(directory / "per_image.csv", rows)
    return rows, summary


def array_sha(array):
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(str(value.shape).encode("ascii"))
    digest.update(value.tobytes())
    return digest.hexdigest()


def bundle_arrays(bundle):
    resized = bundle.get("maps", bundle.get("maps440"))
    if tuple(bundle["maps_native"]) != MAP_ORDER or resized is None or tuple(resized) != MAP_ORDER:
        raise RuntimeError("Map keys/order changed")
    arrays = {}
    for prefix, maps in (("native__", bundle["maps_native"]), ("resized__", resized)):
        for name, tensor in maps.items():
            value = tensor.detach().float().cpu().numpy()
            allowed = (20, 80) if prefix == "native__" else (IMAGE_SIZE,)
            if value.ndim != 4 or value.shape[:2] != (1, 1) or value.shape[-1] not in allowed or value.shape[-2] != value.shape[-1]:
                raise RuntimeError("Invalid map grid: " + prefix + name + str(value.shape))
            arrays[prefix + name] = value[0, 0]
    if "arc_logits80" in bundle:
        tensor = bundle["arc_logits80"].detach().float()
        if not bool(tensor.isfinite().all()):
            raise RuntimeError("Non-finite arc logits")
        value = tensor.sigmoid().cpu().numpy()
        if value.shape != (1, 1, 80, 80):
            raise RuntimeError("Arc prediction grid changed")
        arrays["arc_pred80"] = value[0, 0]
    require_finite(arrays)
    return arrays


def validate_arrays(arrays, old, expected_hashes=None):
    required = {prefix + name for prefix in ("native__", "resized__", "normalized__") for name in MAP_ORDER}
    if not required.issubset(arrays) or set(arrays) - required - {"arc_pred80"}:
        raise RuntimeError("Cached array key coverage changed")
    require_finite(arrays)
    native_sizes = set()
    for name in MAP_ORDER:
        native, resized, normalized = [arrays[prefix + name] for prefix in ("native__", "resized__", "normalized__")]
        if native.shape not in {(20, 20), (80, 80)} or resized.shape != (440, 440) or normalized.shape != (440, 440):
            raise RuntimeError("Cached map grid changed")
        native_sizes.add(native.shape)
        if not np.array_equal(normalized, old.minmax_normalize(resized)) or normalized.min() < 0 or normalized.max() > 1:
            raise RuntimeError("Cached per-map normalization changed")
    if len(native_sizes) != 1:
        raise RuntimeError("Inconsistent native grids within map bundle")
    if "arc_pred80" in arrays and (arrays["arc_pred80"].shape != (80, 80) or arrays["arc_pred80"].min() < 0 or arrays["arc_pred80"].max() > 1):
        raise RuntimeError("Invalid cached arc prediction")
    hashes = {key: array_sha(value) for key, value in arrays.items()}
    if expected_hashes is not None and hashes != expected_hashes:
        raise RuntimeError("Cached per-array SHA256 mismatch")
    return hashes


def _map_cache_binding(meta):
    return meta.get("identity_sha256") or value_sha({key: meta.get(key) for key in ("id", "path", "checkpoint_sha256", "selected_class")})


def save_map_cache(cache, identifier, meta, arrays, old, index_path=None, index=None, fault_hook=None):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    transaction_directory = Path(index_path).parent if index_path is not None else cache
    binding = _map_cache_binding(meta)
    recover_transaction(transaction_directory, binding)
    meta_path, array_path = cache / (identifier + ".json"), cache / (identifier + ".npz")
    if meta_path.exists() or array_path.exists():
        raise RuntimeError("Refusing to overwrite existing localization cache")
    hashes = validate_arrays(arrays, old)
    # A binary handle prevents NumPy suffix rewriting; staged files use Path
    # handles as well, including when the destination contains Unicode.
    handle = io.BytesIO()
    np.savez_compressed(handle, **arrays)
    array_bytes = handle.getvalue()
    meta = dict(meta, array_sha256=hashes, npz_sha256=_bytes_sha(array_bytes), native_size=int(arrays["native__" + MAP_ORDER[0]].shape[0]))
    metadata_bytes = _json_bytes(meta)
    payloads = {array_path: array_bytes, meta_path: metadata_bytes}
    if index_path is not None:
        next_index = dict(index or {})
        next_index[identifier] = dict(json_sha256=_bytes_sha(metadata_bytes), npz_sha256=meta["npz_sha256"])
        payloads[Path(index_path)] = _json_bytes(next_index)
    commit_files(transaction_directory, binding, payloads, fault_hook)
    return meta


def load_map_cache(cache, identifier, expected, old, index_entry=None):
    cache = Path(cache)
    recover_transaction(cache, _map_cache_binding(expected))
    meta_path, array_path = cache / (identifier + ".json"), cache / (identifier + ".npz")
    if not meta_path.exists() or not array_path.exists():
        raise RuntimeError("Incomplete cache; preserve and investigate")
    if index_entry is not None and (sha(meta_path) != index_entry["json_sha256"] or sha(array_path) != index_entry["npz_sha256"]):
        raise RuntimeError("Cache index SHA256 mismatch")
    meta = read_json(meta_path)
    if any(meta.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Cached input/weights/protocol identity changed")
    if sha(array_path) != meta["npz_sha256"]:
        raise RuntimeError("Localization NPZ SHA256 mismatch")
    with array_path.open("rb") as handle, np.load(handle, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    validate_arrays(arrays, old, meta["array_sha256"])
    require_finite(meta)
    pred, probability = _decision(meta["logits"])
    if meta["pred_cls"] != pred or meta["selected_class"] != 1 or abs(meta["vortex_probability"] - float(probability[1])) > 1e-7:
        raise RuntimeError("Cached localization class decision changed")
    if meta["native_size"] != arrays["native__" + MAP_ORDER[0]].shape[0]:
        raise RuntimeError("Cached native size metadata changed")
    return meta, arrays


def localization(model, records, directory, old, matcher, device, identity, folds, negative=False, confirmation_open=True, fault_hook=None):
    import torch
    directory = Path(directory)
    freeze(directory / "identity.json", identity)
    recover_transaction(directory, value_sha(identity))
    cache = directory / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    index_path = directory / "cache_index.json"
    index = read_json(index_path) if index_path.exists() else {}
    if not set(index).issubset({case_id(row) for row in records}):
        raise RuntimeError("Unknown cached image IDs")
    rows, detailed = [], []
    fold_lookup = {identifier: fold for fold in FOLDS[:2] for identifier in folds[fold + "_ids"]}
    if not negative and not confirmation_open:
        records = [record for record in records if fold_lookup[case_id(record)] == "development"]
        if set(index) - {case_id(row) for row in records}:
            raise RuntimeError("Sealed development directory contains confirmation caches")
    for position, record in enumerate(records):
        identifier = case_id(record)
        pixels, original = old.load_grayscale(record["path"], IMAGE_SIZE)
        gt = old.scale_boxes(record.get("boxes", []), record.get("box_coordinate_size") or original, (IMAGE_SIZE, IMAGE_SIZE))
        fold = "shared_guardrail" if negative else fold_lookup[identifier]
        expected = dict(id=identifier, filename=record["filename"], path=record["path"], input_sha256=sha(record["path"]),
                        gt_boxes=gt, fold=fold, identity_sha256=value_sha(identity), selected_class=1,
                        checkpoint_sha256=identity["checkpoint_sha256"], evaluation_size=[440, 440])
        if identifier in index:
            meta, arrays = load_map_cache(cache, identifier, expected, old, index[identifier])
        else:
            if (cache / (identifier + ".json")).exists() or (cache / (identifier + ".npz")).exists():
                raise RuntimeError("Unindexed/orphaned cache; preserve and investigate")
            tensor = old.pixels_to_tensor(pixels).to(device)
            with torch.inference_mode():
                bundle = model.forward_bundle(tensor, return_maps=True)
            arrays = bundle_arrays(bundle)
            for name in MAP_ORDER:
                arrays["normalized__" + name] = old.minmax_normalize(arrays["resized__" + name])
            logit = bundle["logits"].detach().float().cpu().numpy()[0]
            pred, probability = _decision(logit)
            meta = save_map_cache(cache, identifier, dict(expected, original_size=original, logits=logit.tolist(),
                    pred_cls=pred, vortex_probability=float(probability[1]),
                    arc_semantics="optional image-derived auxiliary arc response; not expert spatial annotation"), arrays, old,
                    index_path=index_path, index=index, fault_hook=fault_hook)
            index = read_json(index_path)
        for name in MAP_ORDER:
            evaluation = old.evaluate_map(arrays["normalized__" + name], gt, 0.2, 0.5, matcher)
            common = dict(id=identifier, filename=record["filename"], fold=fold, map=name,
                          pred_cls=meta["pred_cls"], vortex_probability=meta["vortex_probability"])
            if negative:
                if gt:
                    raise RuntimeError("Negative boxes must be empty")
                for gate in GATES:
                    rows.append(dict(common, gate=gate, prediction_count=evaluation["prediction_count"] if gate == "ungated" or meta["pred_cls"] == 1 else 0,
                                     localization_f1=None, localization_recall=None, f1=None, recall=None))
            else:
                keys = ("prediction_count", "gt_count", "tp", "fp", "fn", "precision", "recall", "f1")
                rows.append(dict(common, gate="ungated", **{key: evaluation[key] for key in keys}))
                rows.append(dict(common, gate="classifier_gated", **gated_metrics(evaluation, meta["pred_cls"], len(gt))))
            detailed.append(dict(common, gt_boxes=gt, predictions=evaluation["predictions"], matches=evaluation["matches"]))
        print(f"{identity['name']} {'negatives' if negative else 'localization'} {position + 1}/{len(records)}", flush=True)
    summaries = []
    for name in MAP_ORDER:
        for gate in GATES:
            for fold in (("shared_guardrail",) if negative else FOLDS):
                subset = [row for row in rows if row["map"] == name and row["gate"] == gate and (fold == "all" or row["fold"] == fold)]
                if not negative and not confirmation_open and fold in {"confirmation", "all"}:
                    entries = [row for row in folds["per_image"] if fold == "all" or row["fold"] == fold]
                    metrics = dict(status="withheld", image_count=len(entries), gt_count=sum(row["box_count"] for row in entries),
                                   tp=None, fp=None, fn=None, prediction_count=None, precision=None, recall=None, f1=None)
                else:
                    metrics = negative_summary(subset) if negative else old.pooled_metrics(subset)
                    metrics["status"] = "evaluated"
                summaries.append(dict(name=identity["name"], arm=identity["arm"], seed=identity["seed"], stage=identity["stage"],
                                      map=name, gate=gate, fold=fold, **metrics))
    if len(rows) != len(records) * 8:
        raise RuntimeError("Incomplete localization map/gate table")
    freeze(directory / "per_image.json", rows)
    write_csv(directory / "per_image.csv", rows)
    freeze(directory / "boxes_and_matches.json", detailed)
    freeze(directory / "summary.json", summaries)
    write_csv(directory / "summary.csv", summaries)
    return summaries


def _safe_component(value):
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value) or value in {".", ".."}:
        raise ValueError("Unsafe evaluation stage/arm path component")
    return value


def _verify_completed(directory):
    completed = Path(directory) / "completion.json"
    if completed.exists():
        for row in read_json(completed)["artifacts"]:
            path = assert_inside(directory, row["path"])
            if not path.exists() or sha(path) != row["sha256"]:
                raise RuntimeError("Completed evaluation artifact SHA256 mismatch: " + str(path))


def validate_strength_override(stage, strength_override):
    """Reject public-entry strength changes before preparation or inference."""
    if not str(stage).startswith("mechanism_alpha_"):
        if strength_override is not None:
            raise RuntimeError("Strength override is allowed only for a fixed mechanism stage")
        return
    if str(stage) not in MECHANISM_STRENGTHS or strength_override is None:
        raise RuntimeError("Mechanism stage requires its fixed preregistered strength")
    strength = float(strength_override)
    if not math.isfinite(strength) or strength != MECHANISM_STRENGTHS[str(stage)]:
        raise RuntimeError("Mechanism strength differs from fixed stage alpha")


def confirmation_policy(root, stage, arm=None, seed=None, checkpoint_sha256=None, strength_override=None):
    """Only explicit confirmation/locked mechanism stages may read loc pixels."""
    validate_strength_override(stage, strength_override)
    opened = str(stage) == "confirmation" or str(stage).startswith("mechanism_alpha_")
    if not opened:
        return False, None
    path = Path(root) / "results/selection.json"
    if not path.exists():
        raise RuntimeError("Confirmation requires frozen results/selection.json")
    selection = read_json(path)
    if selection.get("locked") is not True or selection.get("status") != "locked" or selection.get("selection_scope") != "development":
        raise RuntimeError("Confirmation requires an explicitly locked candidate selection")
    if arm is not None and str(stage) == "confirmation":
        plan = selection.get("confirmation_plan", [])
        if not any(row.get("arm") == arm and int(row.get("seed", -1)) == int(seed) and row.get("stage") == "confirmation" for row in plan):
            raise RuntimeError("Requested arm/seed absent from locked confirmation plan")
        expected = selection.get("screen_checkpoint_sha256", {}).get(arm)
        if int(seed) == 2026 and expected is not None and expected != checkpoint_sha256:
            raise RuntimeError("Screen checkpoint differs from locked selection")
    if str(stage).startswith("mechanism_alpha_"):
        if arm is None or arm != selection.get("diagnostic_arm"):
            raise RuntimeError("Requested mechanism object differs from locked selection")
        if seed is None or int(seed) != 2026:
            raise RuntimeError("Mechanism diagnostic requires locked screen seed 2026")
        expected = selection.get("screen_checkpoint_sha256", {}).get(arm)
        if expected is None or checkpoint_sha256 != expected:
            raise RuntimeError("Mechanism checkpoint differs from locked screen weights")
    return True, dict(path=str(path.resolve()), sha256=sha(path))


def evaluate_checkpoint(root, checkpoint_path, name, stage, arm, seed, device="cuda:0", strength_override=None):
    validate_strength_override(stage, strength_override)
    import torch
    root = Path(root).resolve()
    inputs = prepare_inputs(root)
    config = read_json(root / "config.json")
    old, matcher = load_legacy(root.parent)
    checkpoint = Path(checkpoint_path).resolve()
    checkpoint_sha = sha(checkpoint)
    directory = assert_inside(root, root / "results/evaluation" / _safe_component(stage) / _safe_component(arm) / ("seed_" + str(int(seed))))
    _verify_completed(directory)
    confirmation_open, selection_binding = confirmation_policy(root, stage, arm, seed, checkpoint_sha, strength_override)
    model_module = import_file(root / "code/morphology_model.py", "morphology_model")
    source = checkpoint_sha == config["source_checkpoint_sha256"]
    if source:
        if arm not in {"baseline", "source"}:
            raise RuntimeError("Frozen source evaluation requires baseline/source arm")
        model = model_module.build_model(checkpoint=checkpoint, arm="baseline", seed=int(seed), device=device)
        payload = dict(epoch=96, arm="baseline", seed=int(seed), branch_strength=0.0)
    else:
        model, payload = model_module.load_checkpoint(checkpoint, device=device)
        if payload.get("arm") != arm or int(payload.get("seed", -1)) != int(seed) or int(payload.get("epoch", -1)) != 12:
            raise RuntimeError("Checkpoint must match requested arm/seed and fixed final epoch 12")
        recorded_source = payload.get("source_checkpoint_sha256", payload.get("config", {}).get("source_checkpoint_sha256"))
        if recorded_source != config["source_checkpoint_sha256"]:
            raise RuntimeError("Checkpoint source provenance differs from frozen source")
    saved_strength = float(model.branch_strength)
    if strength_override is not None:
        model.set_branch_strength(strength_override)
    model.eval()
    torch.set_num_threads(int(config.get("torch_threads", 4)))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    signatures = dict(inputs["signatures"])
    signatures[str(checkpoint)] = checkpoint_sha
    for code_name in ("evaluate_morphology.py", "morphology_model.py", "structure_modules.py"):
        path = root / "code" / code_name
        signatures[str(path)] = sha(path)
    for path in (root.parent / "补充实验_任务1_2_4_5/code/map_evaluation.py", root.parent / "codex/experiments/pilot_39/code/localization_protocol.py"):
        signatures[str(path)] = sha(path)
    if selection_binding:
        signatures[selection_binding["path"]] = selection_binding["sha256"]
    identity = dict(name=str(name), stage=str(stage), arm=str(arm), seed=int(seed), checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha,
                    epoch=int(payload["epoch"]), source_checkpoint=source, saved_branch_strength=saved_strength,
                    runtime_branch_strength=float(model.branch_strength), effective_branch_strength=float(model.effective_strength),
                    strength_override=None if strength_override is None else float(strength_override), protocol=PROTOCOL,
                    input_manifest_sha256=sha(inputs["paths"]["input_manifest"]), folds_sha256=sha(inputs["paths"]["folds"]),
                    source_signatures=signatures, device=str(device), inference_dtype="float32", torch_version=str(torch.__version__),
                    strict_reload=True, confirmation_open=confirmation_open, selection_binding=selection_binding,
                    localization_history="all 39 images previously observed; internal diagnostic, not blind testing")
    freeze(directory / "identity.json", identity)
    verify_signatures(signatures)
    _, classification = classify(model, inputs["validation"], directory / "classification", old, device, identity,
                                 batch_size=int(config.get("evaluation_batch_size", 2)))
    if source and classification["correct_count"] != 885:
        raise RuntimeError("Frozen source classification oracle changed: expected 885/1095")
    localization_summaries = localization(model, inputs["localization"], directory / "localization", old, matcher, device, identity, inputs["folds"], confirmation_open=confirmation_open)
    negative_summaries = localization(model, inputs["negatives"], directory / "strong_arc_negatives", old, matcher, device, identity, inputs["folds"], negative=True)
    parameters = dict(total=sum(p.numel() for p in model.parameters()), trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      new_total=sum(p.numel() for key, p in model.named_parameters() if key.startswith("morph_")))
    result = dict(status="complete", name=str(name), stage=str(stage), arm=str(arm), seed=int(seed), checkpoint=str(checkpoint),
                  checkpoint_sha256=checkpoint_sha, classification=classification, localization_summaries=localization_summaries,
                  negative_summaries=negative_summaries, parameters=parameters, parameter_count=parameters["total"],
                  trainable_parameter_count=parameters["trainable"], strict_reload=True, primary_checkpoint_epoch=int(payload["epoch"]),
                  saved_branch_strength=saved_strength, runtime_branch_strength=float(model.branch_strength), confirmation_open=confirmation_open,
                  paths=dict(directory=str(directory), identity=str(directory / "identity.json"),
                             classification=str(directory / "classification/summary.json"),
                             localization=str(directory / "localization/summary.json"),
                             negative=str(directory / "strong_arc_negatives/summary.json"),
                             localization_cache=str(directory / "localization/cache"), negative_cache=str(directory / "strong_arc_negatives/cache"),
                             result=str(directory / "result.json"), **inputs["paths"]))
    require_finite(result)
    verify_signatures(signatures)
    freeze(directory / "result.json", result)
    artifacts = [dict(path=str(path.resolve()), sha256=sha(path), bytes=path.stat().st_size)
                 for path in sorted(directory.rglob("*")) if path.is_file() and path.name != "completion.json" and not path.name.endswith(".tmp")]
    freeze(directory / "completion.json", dict(status="complete", checkpoint_sha256=checkpoint_sha, artifacts=artifacts))
    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--name", default="source")
    parser.add_argument("--stage", default="source")
    parser.add_argument("--arm", default="baseline")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--strength-override", type=float)
    args = parser.parse_args()
    if args.prepare_only:
        result = prepare_inputs(args.root)
        print(canonical(dict(paths=result["paths"], data_sha256=result["data_sha256"])))
    else:
        if args.checkpoint is None:
            parser.error("--checkpoint is required unless --prepare-only")
        result = evaluate_checkpoint(args.root, args.checkpoint, args.name, args.stage, args.arm, args.seed, args.device, args.strength_override)
        print(canonical(result))


if __name__ == "__main__":
    main()
