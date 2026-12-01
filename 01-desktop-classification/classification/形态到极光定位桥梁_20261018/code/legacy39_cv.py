"""Explicitly authorized reuse of 39 historical positives: date-grouped OOF CV.

This is a separate internal exploratory experiment. The images and annotations
were already used in historical diagnostics; OOF predictions do not make them
new, prospectively independent events or newly reviewed expert annotations.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import argparse
import copy
import csv
import io
import json
import math
import os
import platform
import re
import traceback
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import bridge_common as common
import transfer_engine as engine
from snapshots.runtime import ProcessLock, atomic_json, sha256, utc_now

ROOT = common.ROOT
SCOPE = "legacy39_date_grouped_cross_validation"
ANNOTATION_SOURCE = "existing provided box annotation; user-authorized reuse; not new expert review"
SEEDS = [26, 42, 2026]
FOLDS = 3
STEPS = 600
MAX_UPDATES = 10800
DISCLOSURE = (
    "Internal exploratory date-grouped cross-validation of 39 historical positive images and 45 "
    "existing provided boxes. These images were already seen in historical diagnostics. Each "
    "OOF prediction excludes its image and entire date group from real-image fine-tuning. This "
    "does not establish new independent events, new expert review, or independence from prior "
    "workflow decisions. The three seeds reuse the same fixed source checkpoint per arm; "
    "they are fine-tuning/sampling seeds, not three independently pretrained sources."
)


def local_input(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("CV control input escapes the project root")
    return path


def control_paths(root, cv):
    return {
        "protocol": root / "protocol_cv.json",
        "base_protocol": root / "protocol.json",
        "manifest": local_input(root, cv["manifest_path"]),
        "authorization": REDACTED_VALUE(root, cv["authorization_path"]),
        "source_binding": root / "source_binding.json",
    }


def validate_authorization(value):
    if (value.get("authorized") is not True or value.get("scope") != SCOPE
            or value.get("originals_modified") is not False):
        raise RuntimeError("Explicit human authorization for legacy39 CV is required")
    if not isinstance(value.get("human_user_instruction"), str) or not value["human_user_instruction"].strip():
        raise RuntimeError("Legacy authorization must preserve the actual human instruction")


def validate_cv_protocol(cv, original_protocol):
    if cv.get("schema_version") != 1:
        raise ValueError("Unsupported CV protocol schema")
    if type(cv.get("folds")) is not int or cv.get("folds") != FOLDS or cv.get("seeds") != SEEDS:
        raise ValueError("Only the frozen 3 folds and seeds 26,42,2026 are authorized")
    if type(cv.get("max_optimizer_updates")) is not int or cv.get("max_optimizer_updates") != MAX_UPDATES:
        raise ValueError("The predeclared CV optimizer budget must be 10800")
    if cv.get("base_protocol") != original_protocol:
        raise RuntimeError("CV base_protocol must be the complete unchanged original protocol")
    override = cv.get("training", {})
    if (override != {"steps": STEPS, "checkpoint_every": 300}
            or any(type(override.get(k)) is not int for k in ("steps", "checkpoint_every"))):
        raise ValueError("Only fixed600 / checkpoint300 CV training overrides are allowed")
    if cv.get("manifest_path") != "data/legacy39.json" or cv.get("authorization_path") != "review/legacy39_authorization.json":
        raise ValueError("Use the explicitly named legacy manifest and authorization")
    base = cv["base_protocol"]
    engine.validate_protocol(base)
    if base["training"].get("encoder_frozen") is not True or base["training"].get("new_real_curve_loss") is not False:
        raise RuntimeError("The CV contrast requires frozen DINO and no invented real curve loss")
    if base["training"].get("effective_batch") != 4 or base["training"].get("microbatch") != 2:
        raise RuntimeError("The frozen CV batch configuration changed")
    if MAX_UPDATES != len(base["arms"]) * FOLDS * len(SEEDS) * STEPS:
        raise RuntimeError("CV budget arithmetic mismatch")


def validate_records(manifest, authorization, *, verify_files=True, historical_records=None):
    """No call to the new-human-review loader and no invented reviewer fields."""
    validate_authorization(authorization)
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("records"), list):
        raise ValueError("Invalid explicit legacy manifest")
    records = copy.deepcopy(manifest["records"])
    if len(records) != 39 or sum(len(r.get("boxes", [])) for r in records) != 45:
        raise ValueError("The authorized legacy set must contain exactly 39 images and 45 boxes")
    ids, hashes, paths, groups, folds = set(), set(), set(), {}, Counter()
    forbidden = {"human_confirmation", "reviewed_by", "full_image_review", "status", "definition_version"}
    for row in records:
        if forbidden.intersection(row):
            raise ValueError("Existing provided labels must not masquerade as new human review")
        if row.get("annotation_source") != ANNOTATION_SOURCE:
            raise ValueError("Legacy annotation provenance is missing or altered")
        if not isinstance(row.get("id"), str) or not row["id"].strip() or row["id"] in ids:
            raise ValueError("Missing or duplicate legacy image ID")
        ids.add(row["id"])
        signature = row.get("sha256", "")
        if not isinstance(signature, str) or not re.fullmatch("[0-9a-f]{64}", signature) or signature in hashes:
            raise ValueError("Missing or duplicate legacy image SHA256")
        hashes.add(signature)
        path = Path(row["path"])
        if not path.is_absolute():
            raise ValueError("Legacy image paths must be absolute and unambiguous")
        canonical = str(path.resolve()).casefold()
        if canonical in paths:
            raise ValueError("Duplicate legacy image path")
        paths.add(canonical)
        match = re.search(r"N(\d{8})G\d{6}", path.name, re.I)
        if not match or row.get("date") != match.group(1) or row.get("group_id") != "DATE_" + match.group(1):
            raise ValueError("Legacy date/group must agree with original filename")
        fold = row.get("fold")
        if type(fold) is not int or fold not in range(FOLDS):
            raise ValueError("Legacy fold must be integer 0,1,2")
        if groups.setdefault(row["group_id"], fold) != fold:
            raise ValueError("An entire date group must remain in one fold")
        folds[fold] += 1
        if any(type(row.get(key)) is not int or row[key] < 1 for key in ("width", "height")):
            raise ValueError("Positive native integer image dimensions are required")
        boxes = row.get("boxes")
        if not isinstance(boxes, list) or not boxes:
            raise ValueError("The legacy39 manifest contains the historical positive set only")
        for box in boxes:
            if (not isinstance(box, list) or len(box) != 4
                    or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in box)):
                raise ValueError("Native xyxy boxes require four finite coordinates")
            if not (0 <= box[0] < box[2] <= row["width"] and 0 <= box[1] < box[3] <= row["height"]):
                raise ValueError("Invalid native legacy box bounds")
        if verify_files:
            if not path.is_file() or sha256(path) != signature:
                raise RuntimeError("Legacy image changed: " + str(path))
            with Image.open(path) as image:
                if image.size != (row["width"], row["height"]):
                    raise RuntimeError("Legacy image dimensions changed")
    if set(folds) != set(range(FOLDS)):
        raise ValueError("Each of the three date-grouped folds must be nonempty")
    if historical_records is not None:
        previous = {row["sha256"]: row for row in historical_records}
        if len(previous) != 39 or set(previous) != hashes:
            raise RuntimeError("Legacy39 must equal the source-bound historical positive image set")
        for row in records:
            old = previous[row["sha256"]]
            if (row["boxes"] != old["boxes"] or row["width"] != old["width"] or row["height"] != old["height"]
                    or str(Path(row["path"]).resolve()).casefold() != str(Path(old["path"]).resolve()).casefold()):
                raise RuntimeError("Existing provided historical annotations must remain unchanged")
    return records


def fold_dataset(records, fold):
    train = [r for r in records if r["fold"] != fold]
    test = [r for r in records if r["fold"] == fold]
    if (not train or not test or {r["id"] for r in train} & {r["id"] for r in test}
            or {r["sha256"] for r in train} & {r["sha256"] for r in test}
            or {r["group_id"] for r in train} & {r["group_id"] for r in test}):
        raise RuntimeError("CV training/test leakage or empty partition")
    return {"train": train, "dev": [], "test": test,
            "readiness": {"ready": True, "mode": SCOPE, "new_human_review": False}}


def required_review_paths(root, cv):
    paths = set(control_paths(root, cv).values())
    for name in ("code", "snapshots"):
        paths.update(p.resolve() for p in (root / name).rglob("*.py") if "__pycache__" not in p.parts)
    return {p.resolve() for p in paths}


def verify_receipt(path, required):
    """A receipt freezes every listed file and must cover the complete required set."""
    if not path.is_file():
        return {"passed": False, "reason": "Independent review receipt is missing", "path": str(path)}
    value = common.read_json(path)
    if value.get("status") != "PASS":
        return {"passed": False, "reason": "Independent review is not PASS", "path": str(path)}
    checked = set()
    for row in value.get("files", []):
        file = Path(row["path"])
        file = (path.parents[1] / file).resolve() if not file.is_absolute() else file.resolve()
        if file in checked or not file.is_file() or sha256(file) != row.get("sha256"):
            return {"passed": False, "reason": "Duplicate or changed reviewed file: " + str(file)}
        checked.add(file)
    missing = sorted(str(p) for p in required - checked)
    if missing:
        return {"passed": False, "reason": "Review does not cover current required files", "missing": missing}
    return {"passed": True, "path": str(path), "sha256": sha256(path), "checked_files": len(checked)}


def runtime_info(device):
    return {"python": sys.executable, "python_version": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "device": str(device), "cuda": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "threads": torch.get_num_threads(), "deterministic": True}


def inspect_inputs(root, device):
    cv = common.read_json(root / "protocol_cv.json")
    paths = control_paths(root, cv)
    sources = common.verify_sources()
    validate_cv_protocol(cv, common.read_json(paths["base_protocol"]))
    authorization = REDACTED_VALUE(paths["authorization"])
    history_paths = [Path(r["path"]) for r in sources["files"] if Path(r["path"]).name == "diagnostic_manifest.json"]
    if len(history_paths) != 1:
        raise RuntimeError("Exactly one source-bound historical diagnostic manifest is required")
    historical = common.read_json(history_paths[0])["groups"]["positive"]
    records = validate_records(common.read_json(paths["manifest"]), authorization, historical_records=historical)
    folds = [fold_dataset(records, fold) for fold in range(FOLDS)]
    for row in records:
        engine.detection_targets([engine.scale_boxes(row["boxes"], row["width"], row["height"])])
    engine_required = {root / "code/transfer_engine.py", root / "code/test_engine.py", root / "code/bridge_common.py"}
    engine_required.update((root / "snapshots").rglob("*.py"))
    engine_review = verify_receipt(root / "review/engine_acceptance.json", {p.resolve() for p in engine_required})
    cv_review = verify_receipt(root / "review/cv_acceptance.json", required_review_paths(root, cv))
    report = {"status": "PASS", "mode": "read_only_check", "training_launched": False,
              "images": len(records), "boxes": sum(len(r["boxes"]) for r in records),
              "date_groups": len({r["group_id"] for r in records}), "folds": [
                  {"fold": i, "train_images": len(d["train"]), "test_images": len(d["test"]),
                   "test_boxes": sum(len(r["boxes"]) for r in d["test"]), "dev_images": 0,
                   "test_date_groups": sorted({r["group_id"] for r in d["test"]})} for i, d in enumerate(folds)],
              "optimizer_updates_planned": MAX_UPDATES, "runtime": runtime_info(device),
              "source_binding_sha256": sources["binding_sha256"], "source_verification": "PASS",
              "independent_engine_review": engine_review, "independent_cv_review": cv_review,
              "run_ready": engine_review["passed"] and cv_review["passed"], "scope": DISCLOSURE}
    return cv, sources, records, report


def cv_binding_payload(root, cv, sources, records, device):
    files = required_review_paths(root, cv)
    files.update((root / "review/engine_acceptance.json", root / "review/cv_acceptance.json"))
    return {"schema_version": 1, "mode": SCOPE, "project_root": str(root.resolve()), "protocol": cv,
            "files": [engine.bound_file(path) for path in sorted(files, key=str)],
            "source_binding_sha256": sources["binding_sha256"],
            "source_files": [engine.bound_file(Path(r["path"])) for r in sources["files"]],
            "inputs": [{"id": r["id"], **engine.bound_file(r["path"])} for r in records],
            "records_sha256": engine.digest_object(records), "runtime": runtime_info(device),
            "fold_assignments": [{"fold": fold, "train_ids": [r["id"] for r in fold_dataset(records, fold)["train"]],
                                  "test_ids": [r["id"] for r in fold_dataset(records, fold)["test"]]}
                                 for fold in range(FOLDS)],
            "preprocess": engine.PREPROCESS, "selection": "fixed last optimizer step; no development split or test tuning",
            "run_order": "fold, then seed, then fixed source arm order; lock both finals before fold evaluation",
            "scope": DISCLOSURE}


def bind_cv(run_dir, payload):
    path = run_dir / "binding.json"
    if path.exists():
        previous = common.read_json(path)
        if previous.get("payload") != payload or previous.get("payload_sha256") != engine.digest_object(payload):
            raise RuntimeError("CV binding changed; this frozen experiment cannot be overwritten or silently restarted")
    else:
        if any(run_dir.iterdir()):
            raise RuntimeError("Unbound CV output directory is not empty")
        atomic_json(path, {"created_utc": utc_now(), "payload_sha256": engine.digest_object(payload), "payload": payload})
    return sha256(path)


def job_protocol(cv, seed):
    protocol = copy.deepcopy(cv["base_protocol"])
    protocol["training"].update(cv["training"])
    protocol["training"]["seed"] = seed
    protocol["annotation"]["source"] = ANNOTATION_SOURCE
    protocol["annotation"].update(whole_image_review_required=False, new_human_review=False,
                                  legacy_authorization_scope=SCOPE)
    protocol["evaluation"] = {"scope": DISCLOSURE, "test_only_after_both_finals_locked": True,
                              "select_weights_on_test": False, "development_split": "none; fixed final and thresholds"}
    protocol["budget"] = {"arms": 2, "optimizer_steps_total": 1200, "automatic_search": False}
    return protocol


def batch_order(records, protocol):
    t = protocol["training"]
    return [{"step": step, "sample_ids": [r["id"] for r in engine.batch_records(records, t["seed"], step, t["effective_batch"])]}
            for step in range(1, t["steps"] + 1)]


def verify_pairing(finals, dataset, protocol, binding_sha, device):
    expected = batch_order(dataset["train"], protocol)
    for final in finals:
        arm = next(a for a in protocol["arms"] if a["name"] == final["arm"])
        saved = torch.load(final["path"], map_location="cpu", weights_only=False)
        engine.validate_resume(saved, arm, protocol["training"], binding_sha, dataset["train"], device)
        if [{"step": h["step"], "sample_ids": h["sample_ids"]} for h in saved["history"]] != expected:
            raise RuntimeError("The two arms must consume exactly the same actual image batches")
        del saved
    return {"paired_actual_batch_order_verified": True, "steps": len(expected),
            "batch_order_sha256": engine.digest_object(expected)}


def validate_oof_records(rows, originals, seed, arm):
    expected = {r["id"]: r for r in originals}
    if len(rows) != 39 or Counter(r["id"] for r in rows) != Counter(expected.keys()):
        raise RuntimeError("Each seed/arm must contain every legacy image exactly once OOF")
    for row in rows:
        original = expected[row["id"]]
        if (row.get("cv_seed") != seed or row.get("arm") != arm or row.get("held_out_fold") != original["fold"]
                or row.get("group_id") != original["group_id"] or row.get("image_sha256") != original["sha256"]
                or row.get("ground_truth_boxes_native") != original["boxes"]
                or row.get("annotation_source") != ANNOTATION_SOURCE):
            raise RuntimeError("OOF identity, held-out fold, or original annotation mismatch")
        if any(type(row.get(k)) is not int or row[k] < 0 for k in ("tp", "fp", "fn", "gt_count")):
            raise RuntimeError("OOF match counts must be nonnegative integers")
        if row["gt_count"] != len(original["boxes"]) or row["tp"] + row["fn"] != row["gt_count"]:
            raise RuntimeError("OOF ground-truth count mismatch")
        if "predictions_native" in row and row["tp"] + row["fp"] != len(row["predictions_native"]):
            raise RuntimeError("OOF prediction count mismatch")
        if row.get("new_human_review") is not False or row.get("historically_seen_by_workflow") is not True:
            raise RuntimeError("OOF historical provenance disclosure is required")
    return engine.pooled_metrics(rows)


def atomic_csv(path, fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    temporary = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        handle.write(stream.getvalue())
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def aggregate(run_dir, cv, originals, jobs, binding_sha):
    summary_rows, per_fold, csv_rows, artifacts = [], [], [], []
    for seed in SEEDS:
        for arm in cv["base_protocol"]["arms"]:
            rows = []
            for fold in range(FOLDS):
                job = jobs[(fold, seed)]
                target = job["directory"] / "evaluation/test" / arm["name"]
                group = []
                for original in fold_dataset(originals, fold)["test"]:
                    import hashlib
                    key = hashlib.sha256(original["id"].encode()).hexdigest()[:20]
                    row = common.read_json(target / (key + ".json"))
                    if row.get("binding_sha256") != job["binding_sha256"]:
                        raise RuntimeError("OOF evaluation has a different subrun binding")
                    row.update(cv_seed=seed, held_out_fold=fold, date=original["date"], annotation_source=ANNOTATION_SOURCE,
                               new_human_review=False, historically_seen_by_workflow=True)
                    rows.append(row)
                    group.append(row)
                per_fold.append({"seed": seed, "arm": arm["name"], "fold": fold,
                                 "images": len(group), **{k: v for k, v in engine.pooled_metrics(group).items() if k != "f1_definition"}})
            metrics = validate_oof_records(rows, originals, seed, arm["name"])
            item = {"seed": seed, "arm": arm["name"], "images": len(rows), **metrics}
            summary_rows.append(item)
            path = run_dir / f"oof_seed_{seed}_{arm['name']}.json"
            atomic_json(path, {"binding_sha256": binding_sha, "scope": DISCLOSURE, "metrics": metrics, "records": rows})
            artifacts.append(engine.bound_file(path))
            for row in rows:
                csv_rows.append({"seed": seed, "arm": arm["name"], "fold": row["held_out_fold"], "id": row["id"],
                                 "date": row["date"], "group_id": row["group_id"], "image_sha256": row["image_sha256"],
                                 **{k: row[k] for k in ("tp", "fp", "fn", "gt_count")},
                                 "native_boxes": json.dumps(row["ground_truth_boxes_native"], separators=(",", ":")),
                                 "native_predictions": json.dumps(row["predictions_native"], separators=(",", ":")),
                                 "center_heatmap": row["center_heatmap"], "final_sha256": row["final_sha256"],
                                 "annotation_source": ANNOTATION_SOURCE, "scope": SCOPE})
    fields = ["seed", "arm", "fold", "id", "date", "group_id", "image_sha256", "tp", "fp", "fn", "gt_count",
              "native_boxes", "native_predictions", "center_heatmap", "final_sha256", "annotation_source", "scope"]
    atomic_csv(run_dir / "oof_source.csv", fields, csv_rows)
    metric_fields = ["seed", "arm", "images", "tp", "fp", "fn", "gt_count", "precision", "recall", "f1"]
    atomic_csv(run_dir / "seed_metrics.csv", metric_fields, [{k: row[k] for k in metric_fields} for row in summary_rows])
    atomic_csv(run_dir / "fold_metrics.csv", ["seed", "arm", "fold", "images", "tp", "fp", "fn", "gt_count", "precision", "recall", "f1"], per_fold)
    statistics = {}
    for arm in cv["base_protocol"]["arms"]:
        arm_rows = [r for r in summary_rows if r["arm"] == arm["name"]]
        statistics[arm["name"]] = {key: {"mean": float(np.mean([r[key] for r in arm_rows])),
                                              "sample_sd": float(np.std([r[key] for r in arm_rows], ddof=1))}
                                  for key in ("precision", "recall", "f1") if all(r[key] is not None for r in arm_rows)}
    differences = [{"seed": seed, "geometry_minus_box_pooled_f1":
                    next(r["f1"] for r in summary_rows if r["seed"] == seed and r["arm"] == "geometry_pretrained")
                    - next(r["f1"] for r in summary_rows if r["seed"] == seed and r["arm"] == "box_pretrained")}
                   for seed in SEEDS]
    summary = {"status": "complete", "binding_sha256": binding_sha, "scope": DISCLOSURE,
               "oof_images_per_seed_arm": 39, "boxes_per_seed_arm": 45, "seeds": SEEDS,
               "seed_metrics": summary_rows, "per_fold": per_fold, "three_seed_mean_and_sample_sd": statistics,
               "paired_seed_differences_exploratory": differences,
               "aggregation": "Per seed/arm pool TP/FP/FN across all 39 OOF images, then compute F1. Fold F1 values are never averaged to replace pooled F1.",
               "uncertainty": "Seed SD describes fine-tuning variation of the same source initialization. It is not independent-event uncertainty or a confidence interval.",
               "artifacts": artifacts + [engine.bound_file(run_dir / name) for name in ("oof_source.csv", "seed_metrics.csv", "fold_metrics.csv")]}
    atomic_json(run_dir / "summary.json", summary)
    return summary


def write_status(run_dir, state, **values):
    value = {"updated_utc": utc_now(), "state": state, "mode": SCOPE, "scope": DISCLOSURE, **values}
    atomic_json(run_dir / "status.json", value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def run_cv(root, device):
    cv, sources, records, report = inspect_inputs(root, device)
    if not report["run_ready"]:
        raise RuntimeError("Both independent engine and CV acceptance must pass and cover current files: "
                           + json.dumps({k: report[k] for k in ("independent_engine_review", "independent_cv_review")}, ensure_ascii=False))
    run_dir = root / "results/legacy39_cv"
    run_dir.mkdir(parents=True, exist_ok=True)
    binding_sha = bind_cv(run_dir, cv_binding_payload(root, cv, sources, records, device))
    jobs, completed_updates = {}, 0
    write_status(run_dir, "running", binding_sha256=binding_sha, completed_optimizer_updates=0, planned_optimizer_updates=MAX_UPDATES)
    for fold in range(FOLDS):
        dataset = fold_dataset(records, fold)
        for seed in SEEDS:
            protocol = job_protocol(cv, seed)
            directory = run_dir / f"fold_{fold}" / f"seed_{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            payload = {"schema_version": 1, "mode": SCOPE, "parent_binding_sha256": binding_sha,
                       "fold": fold, "seed": seed, "protocol": protocol,
                       "train_ids": [r["id"] for r in dataset["train"]], "dev_ids": [],
                       "test_ids": [r["id"] for r in dataset["test"]],
                       "batch_order_sha256": engine.digest_object(batch_order(dataset["train"], protocol))}
            sub_sha = engine.bind_or_verify(directory, payload)
            jobs[(fold, seed)] = {"directory": directory, "binding_sha256": sub_sha}
            finals = []
            for arm in protocol["arms"]:
                write_status(run_dir, "training", fold=fold, seed=seed, arm=arm["name"],
                             completed_optimizer_updates=completed_updates, planned_optimizer_updates=MAX_UPDATES,
                             resume_index=str(directory / "checkpoints" / arm["name"] / "resume.json"), binding_sha256=binding_sha)
                finals.append(engine.train_arm(arm, protocol, dataset, sub_sha, directory, device))
                completed_updates += STEPS
            pairing = verify_pairing(finals, dataset, protocol, sub_sha, device)
            engine.lock_finals(directory, finals, protocol, sub_sha)
            atomic_json(directory / "paired_batches.json", {"binding_sha256": sub_sha, **pairing})
            write_status(run_dir, "evaluating_locked_finals", fold=fold, seed=seed,
                         completed_optimizer_updates=completed_updates, planned_optimizer_updates=MAX_UPDATES, binding_sha256=binding_sha)
            for arm in protocol["arms"]:
                engine.evaluate_arm(arm, protocol, dataset, directory, sub_sha, device, split="test")
    summary = aggregate(run_dir, cv, records, jobs, binding_sha)
    write_status(run_dir, "complete", completed_optimizer_updates=completed_updates,
                 planned_optimizer_updates=MAX_UPDATES, binding_sha256=binding_sha,
                 summary=engine.bound_file(run_dir / "summary.json"), metrics=summary["three_seed_mean_and_sample_sd"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Read-only source/data/fold checks; zero optimizer updates")
    mode.add_argument("--run", action="store_true", help="Run only the frozen independently accepted CV experiment")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    owns_lock = False
    try:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        device = torch.device(args.device)
        if args.check:
            _, _, _, report = inspect_inputs(ROOT, device)
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        else:
            with ProcessLock(ROOT):
                owns_lock = True
                run_cv(ROOT, device)
    except BaseException as exc:
        error = {"utc": utc_now(), "mode": SCOPE, "training_requested": args.run,
                 "error_type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        if args.run:
            # A rejected competing PID cannot overwrite the active process status.
            error_path = ROOT / "results/errors" / ("legacy39_cv_" + uuid.uuid4().hex + ".json")
            atomic_json(error_path, error)
            run_dir = ROOT / "results/legacy39_cv"
            if owns_lock and (run_dir / "binding.json").is_file():
                write_status(run_dir, "failed", error=engine.bound_file(error_path))
        print(json.dumps(error, ensure_ascii=False, indent=2), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
