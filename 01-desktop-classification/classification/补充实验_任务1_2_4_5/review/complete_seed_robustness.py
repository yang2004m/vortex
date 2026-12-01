"""Extend frozen-model robustness to seeds 42/2026 after pipeline PID 41512 exits.

No training, protocol edits or replacement of prior numerical results. Run with
the installed classification interpreter. All preflight checks happen before
torch is imported. --preflight-only performs no GPU work and writes no results.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

SUPPLEMENT = Path(__file__).resolve().parents[1]
PROJECT = SUPPLEMENT.parent
RESULTS = Path(r"D:\CodexExperiments\classification\20261014_tasks1245")
PIPELINE_PID = 41512
SEEDS = (42, 2026)
CODE_HASHES = {
    "code/pipeline.py": "98055b5aeffc14c014ec15d497e45ef07ac4d9f4e392085ac24b2c4e4dadca3f",
    "code/map_evaluation.py": "960a293f97fd6f5f6269d2534a7fef61249e433ad2cacbf434a7e75f860eaed5",
    "code/robustness.py": "18479427d3a32c70dddee326a27675014d1dff44100702ae7339ae4ecbfbc950",
    "code/backbone_variants.py": "f1aed5e95f1ed6627f9f38f398416e319fc6797009c03ac93b35bc91683890ee",
    "code/complexity.py": "7c8ba25c39f0effe2883f45bef67870413a7d33d2bdcfe3a45b02de0b98ac399",
    "code/evaluation_checks.py": "ee688f044676653c0eab1bd9b12b198f79cafa0d3858146c625e6c3a51464865",
    "code/training.py": "d4a845dc5bb7b8dc690f194f613ca0bdd4368c9b5836bb8cb50891169a6eeda8",
    "code/training_checks.py": "1987550b7091200bfbbe35d25feecc9be5540a5d1d6a96f14ce185c3a5beaa38",
    "labels/difficulty_manifest_ai.csv": "b2264921cfc69cd545a09b4321418dfe343da34f69df4180ba9cc2dba872b8b0",
    "labels/strong_arc_negatives.csv": "719fd6517d5a77867d3b9e8a0e67cad9886300d6c32ec2cd3c1e4c826c2cfd85",
}
PROJECT_HASHES = {
    "VIT/models/Deit.py": "92d595dd3d5b4193273a5462a481cc795d13c6e0567fd76ea4310a227e8c14de",
    "VIT/models/VIT.py": "8a2933e5631caeda69fa6b1dafdab00f26d11bde91172467b8e92ec6f68159b3",
    "codex/paper_experiment_codes/01_PPCAM分类训练/model.py": "11046c0a2c0d5fe6696cd099a7f05b1ed1b6773051e8e6d55212f9d7a510e183",
    "codex/experiments/pilot_39/code/localization_protocol.py": "60d13fcb274361e9e0a4d25d12a272d31f9bfb85963f27d88928e8cc2407bd9b",
    "codex/experiments/pilot_39/code/runtime_bootstrap.py": "085a552f7be4accc227d5a21d34e928625732b6a4b942a085d1ddce4e1ef9135",
    "data/Aurora/box.txt": "35a68ba6b0d642d869a579427247672412d5c7fcef71abe4ca7a9a1ccaa842c4",
}


def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def log(event, **fields):
    print(json.dumps({"time": timestamp(), "event": event, **fields}, ensure_ascii=True), flush=True)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def freeze(path, payload):
    payload = json.loads(json.dumps(payload, ensure_ascii=False))
    path = Path(path)
    if path.exists():
        if read_json(path) != payload:
            raise ValueError("Existing extension binding mismatch; refusing overwrite: " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)


def process_is_running(pid):
    if os.name != "nt":
        raise RuntimeError("This guard requires Windows process APIs")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x00100000 | 0x1000, False, int(pid))
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # ERROR_INVALID_PARAMETER: PID no longer exists.
            return False
        raise OSError(error, "Cannot prove that PID has exited: " + str(pid))
    try:
        result = kernel.WaitForSingleObject(handle, 0)
        if result == 0:
            return False
        if result == 258:
            return True
        raise RuntimeError("Unexpected process wait result: " + str(result))
    finally:
        kernel.CloseHandle(handle)


def require_pipeline_finished(root):
    if process_is_running(PIPELINE_PID):
        raise RuntimeError(f"Pipeline PID {PIPELINE_PID} is still running; no GPU work permitted")
    status = read_json(root / "pipeline_status.json")
    active_pid = status.get("pid")
    if active_pid and int(active_pid) != PIPELINE_PID and process_is_running(active_pid):
        raise RuntimeError("A replacement pipeline process is running: " + str(active_pid))
    required = ["trained_spatial_channel_seed_26", "trained_spatial_channel_seed_42",
                "trained_spatial_channel_seed_2026", "structural_complexity"]
    missing = [name for name in required if status.get("stages", {}).get(name, {}).get("status") != "complete"]
    if missing or status.get("active_stage"):
        raise RuntimeError("Main numerical pipeline is not complete: " + repr(missing))
    if status.get("status") not in {"complete", "phase_complete", "report_needs_repair"}:
        raise RuntimeError("Unacceptable main pipeline status: " + str(status.get("status")))
    return status


def case_id(path):
    return hashlib.sha256(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:16]


def checked_training(root, seed, verify_inputs=False):
    directory = root / "training/spatial_channel" / f"seed_{seed:04d}"
    config, status = read_json(directory / "resolved_config.json"), read_json(directory / "run_status.json")
    if (config["variant"] != "spatial_channel" or config["seed"] != seed or config["epochs"] != 100
            or status.get("status") != "completed" or status.get("completed_epoch") != 100):
        raise ValueError("Training completion/configuration mismatch: " + str(directory))
    metrics = read_json(directory / "best_metrics.json")
    checkpoint = directory / "best.pt"
    if (metrics != status.get("best") or metrics.get("strict_reload") is not True
            or metrics.get("seed") != seed or metrics.get("variant") != "spatial_channel"
            or metrics.get("samples") != 1095 or metrics.get("checkpoint_sha256") != sha(checkpoint)):
        raise ValueError("Formal best metrics/checkpoint binding mismatch: " + str(directory))
    provenance, after = read_json(directory / "provenance.json"), read_json(directory / "integrity_after.json")
    for name in ("data_sha256", "source_hashes"):
        if provenance[name] != after[name]:
            raise ValueError("Training pre/post integrity mismatch: " + str(directory))
    for path, expected in provenance["source_hashes"].items():
        if sha(path) != expected:
            raise ValueError("Training source hash has changed: " + path)
    inputs = csv_rows(directory / "input_manifest.csv")
    normalized = [{"split": r["split"], "class_id": int(r["class_id"]), "relative_path": r["relative_path"],
                   "size_bytes": int(r["size_bytes"]), "sha256": r["sha256"]} for r in inputs]
    digest = hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()
    if digest != provenance["data_sha256"] or len(inputs) != 5475:
        raise ValueError("Training input manifest signature mismatch: " + str(directory))
    data_root = Path(config["data_root"]).resolve()
    expected_names = {r["relative_path"] for r in inputs}
    if len(expected_names) != 5475:
        raise ValueError("Duplicate training manifest records")
    if verify_inputs:
        suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        actual = {p.relative_to(data_root).as_posix() for split in ("train", "val")
                  for p in (data_root / split).rglob("*") if p.is_file() and p.suffix.lower() in suffixes}
        if actual != expected_names:
            raise ValueError("Physical dataset inventory differs from the training manifest")
        for row in inputs:
            path = Path(row["absolute_path"]).resolve()
            if (not path.is_relative_to(data_root) or path.relative_to(data_root).as_posix() != row["relative_path"]
                    or path.stat().st_size != int(row["size_bytes"]) or sha(path) != row["sha256"]):
                raise ValueError("Training input changed: " + str(path))
    return {"seed": seed, "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": sha(checkpoint),
            "data_sha256": digest, "data_root": str(data_root), "input_manifest_sha256": sha(directory / "input_manifest.csv")}, inputs


def protected_snapshot(destination):
    return {p.relative_to(destination).as_posix(): sha(p) for p in sorted(destination.rglob("*"))
            if p.is_file() and p.relative_to(destination).parts[0] not in {"robustness", "strong_arc_negative_diagnostic"}}


def check_existing_config_templates(root, destination):
    """Precheck every old config before a resumed runner can rewrite anything."""
    anchor = root / "new_models/trained_spatial_channel_seed_26"
    report = read_json(destination / "localization_fixed_vortex/config.json")["checkpoint"]
    for name in ("robustness", "strong_arc_negative_diagnostic"):
        for path in (destination / name).rglob("config.json"):
            template_path = anchor / path.relative_to(destination)
            if not template_path.exists():
                raise ValueError("Existing output has no anchor configuration template: " + str(path))
            template = read_json(template_path)
            if "checkpoint" in template:
                template["checkpoint"] = report
            if read_json(path) != template:
                raise ValueError("Existing result configuration differs from the frozen anchor: " + str(path))


def preflight(root):
    require_pipeline_finished(root)
    for relative, expected in CODE_HASHES.items():
        if sha(SUPPLEMENT / relative) != expected:
            raise ValueError("Frozen supplementary source/label signature mismatch: " + relative)
    for relative, expected in PROJECT_HASHES.items():
        if sha(PROJECT / relative) != expected:
            raise ValueError("Frozen source/annotation signature mismatch: " + relative)
    protocol = read_json(root / "protocol.json")
    if protocol.get("seeds") != [26, 42, 2026] or protocol.get("robustness_anchor_seed") != 26:
        raise ValueError("Unexpected original protocol; extension cannot alter its scope")
    training, canonical_inputs = {}, None
    for seed in (26, 42, 2026):
        binding, inputs = checked_training(root, seed, verify_inputs=seed == 26)
        training[seed] = binding
        if canonical_inputs is None:
            canonical_inputs = inputs
        elif inputs != canonical_inputs:
            raise ValueError("Three training seeds used different input manifests")
    anchor = read_json(root / "new_models/trained_spatial_channel_seed_26/localization_fixed_vortex/config.json")
    loc_inputs = anchor["input_manifest"]
    if len(loc_inputs) != 39 or sum(len(r["boxes"]) for r in loc_inputs) != 45:
        raise ValueError("Unexpected localization inventory")
    for row in loc_inputs:
        if case_id(row["path"]) != row["id"] or sha(row["path"]) != row["sha256"]:
            raise ValueError("Localization source changed: " + row["path"])
    for seed, binding in training.items():
        destination = root / "new_models" / f"trained_spatial_channel_seed_{seed}"
        existing = read_json(destination / "localization_fixed_vortex/config.json")
        if (existing.get("class_strategy") != "fixed" or existing.get("target_class") != 1
                or existing.get("input_manifest") != loc_inputs
                or existing.get("checkpoint", {}).get("checkpoint_sha256") != binding["checkpoint_sha256"]):
            raise ValueError("Existing model localization is not bound to the formal best checkpoint: " + str(destination))
    negatives = csv_rows(SUPPLEMENT / "labels/strong_arc_negatives.csv")
    val = {str(Path(r["absolute_path"]).resolve()): r for r in canonical_inputs if r["split"] == "val"}
    if len(negatives) != 40 or len({r["id"] for r in negatives}) != 40:
        raise ValueError("Strong-arc negative inventory must contain exactly 40 unique images")
    for row in negatives:
        path = str(Path(row["path"]).resolve())
        if path not in val or int(val[path]["class_id"]) != 0 or case_id(path) != row["id"]:
            raise ValueError("Negative is not retained validation class0: " + path)
    manifest = {"extension": "complete frozen robustness across all three new serial Spatial+Channel seeds",
                "additional_model_seeds": list(SEEDS), "existing_anchor_seed": 26,
                "perturbation_seed": 26, "condition_count_including_clean": 19,
                "no_training": True, "no_legacy_checkpoint_pooling": True,
                "original_protocol_preserved_sha256": sha(root / "protocol.json"),
                "results_root": str(root.resolve()), "target_class": 1,
                "source_hashes": CODE_HASHES, "project_hashes": PROJECT_HASHES,
                "training": {str(k): v for k, v in training.items()},
                "localization_input_manifest": loc_inputs,
                "negative_ids": [r["id"] for r in negatives],
                "script_sha256": sha(__file__),
                "auditor_sha256": sha(Path(__file__).with_name("validate_three_seed_results.py")),
                "scene_label_scope": "AI visual screening, exploratory, not expert annotation",
                "unchanged_plan": "original protocol remains anchor26; this independently signed extension adds seeds42/2026"}
    return manifest, canonical_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    root = args.output_root.resolve()
    log("preflight_started", pipeline_pid=PIPELINE_PID)
    manifest, training_inputs = preflight(root)
    log("preflight_passed", additional_seeds=list(SEEDS), original_protocol_sha256=manifest["original_protocol_preserved_sha256"])
    if args.preflight_only:
        return 0
    extension = root / "extensions/three_seed_robustness"
    extension.mkdir(parents=True, exist_ok=True)
    import msvcrt
    with (extension / "run.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        freeze(extension / "extension_manifest.json", manifest)
        # Refuse foreign existing result directories before importing torch.
        for seed in SEEDS:
            binding = extension / f"seed_{seed}_binding.json"
            destination = root / "new_models" / f"trained_spatial_channel_seed_{seed}"
            if not binding.exists() and any(p.exists() and any(p.iterdir()) for p in
                (destination / "robustness", destination / "strong_arc_negative_diagnostic")):
                raise ValueError("Existing unsigned extension outputs; refusing to overwrite " + str(destination))
            freeze(binding, {"manifest_sha256": sha(extension / "extension_manifest.json"), "seed": seed,
                             "checkpoint": manifest["training"][str(seed)]})
            snapshot_path = extension / f"seed_{seed}_output_hashes.json"
            if snapshot_path.exists():
                current = {p.relative_to(destination).as_posix(): sha(p) for name in ("robustness", "strong_arc_negative_diagnostic")
                           for p in sorted((destination / name).rglob("*")) if p.is_file()}
                if current != read_json(snapshot_path):
                    raise ValueError("Previously completed extension outputs have changed: " + str(destination))
            check_existing_config_templates(root, destination)
        os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(SUPPLEMENT / "code"))
        import torch
        from map_evaluation import imagefolder_records, load_checkpoint_model, parse_box_file, run_localization
        from robustness import run_robustness
        from validate_three_seed_results import Audit, audit_robustness, audit_localization, run_audit
        validation = imagefolder_records(Path(manifest["training"]["26"]["data_root"]) / "val", ["0", "1"])
        localization = parse_box_file(PROJECT / "data/Aurora/box.txt", PROJECT / "data/Aurora/loc_test")
        negatives = [{"filename": Path(r["path"]).name, "path": str(Path(r["path"]).resolve()),
                      "boxes": [], "negative_class_label": 0} for r in csv_rows(SUPPLEMENT / "labels/strong_arc_negatives.csv")]
        if len(validation) != 1095 or len(localization) != 39:
            raise ValueError("Evaluation record count changed after preflight")
        status = {"status": "running", "pid": os.getpid(), "started_at": timestamp(), "completed_seeds": []}
        write_json(extension / "status.json", status)
        for seed in SEEDS:
            require_pipeline_finished(root)
            destination = root / "new_models" / f"trained_spatial_channel_seed_{seed}"
            protected = protected_snapshot(destination)
            checkpoint = Path(manifest["training"][str(seed)]["checkpoint"])
            if sha(checkpoint) != manifest["training"][str(seed)]["checkpoint_sha256"]:
                raise ValueError("Checkpoint changed after preflight: " + str(checkpoint))
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if (payload.get("variant") != "spatial_channel" or payload.get("seed") != seed
                    or payload.get("classes") != ["0", "1"] or payload.get("class_to_idx") != {"0": 0, "1": 1}):
                raise ValueError("Checkpoint metadata/class order mismatch: " + str(checkpoint))
            del payload
            model, classes, report = load_checkpoint_model(PROJECT, checkpoint, "cuda", classes=["0", "1"], for_localization=True)
            if report != read_json(destination / "localization_fixed_vortex/config.json")["checkpoint"]:
                raise ValueError("Model loader signature differs from completed localization: " + str(destination))
            # Existing signed partial caches must have compatible configs and
            # finite records; the original freeze_config checks still execute.
            existing = Audit()
            audit_robustness(existing, destination, expected_complete=False, deep_cache=True)
            audit_localization(existing, destination / "strong_arc_negative_diagnostic", expected_count=40,
                               expected_gt=0, expected_complete=False, deep_cache=True)
            if existing.errors:
                existing.save(SUPPLEMENT / "review", f"extension_existing_seed_{seed}")
                raise ValueError("Existing extension outputs fail consistency checks; refusing overwrite")
            log("seed_started", seed=seed, checkpoint_sha256=report["checkpoint_sha256"])
            run_robustness(model, validation, localization, destination / "robustness", "cuda",
                           classes=classes, batch_size=4, loc_batch_size=1, checkpoint_report=report,
                           difficulty_manifest=SUPPLEMENT / "labels/difficulty_manifest_ai.csv", seed=26)
            run_localization(model, negatives, destination / "strong_arc_negative_diagnostic", "cuda",
                             class_strategy="fixed", target_class=1, checkpoint_report=report, batch_size=1)
            if protected_snapshot(destination) != protected or sha(root / "protocol.json") != manifest["original_protocol_preserved_sha256"]:
                raise ValueError("An original localization/sensitivity/complexity/protocol artifact changed")
            audit = Audit()
            audit_robustness(audit, destination, expected_complete=True, deep_cache=True)
            audit_localization(audit, destination / "strong_arc_negative_diagnostic", 40, 0, deep_cache=True)
            report_path = audit.save(SUPPLEMENT / "review", f"extension_seed_{seed}")
            if audit.errors:
                raise ValueError("Completed seed failed acceptance; see " + str(report_path))
            write_json(extension / f"seed_{seed}_output_hashes.json",
                       {p.relative_to(destination).as_posix(): sha(p) for name in ("robustness", "strong_arc_negative_diagnostic")
                        for p in sorted((destination / name).rglob("*")) if p.is_file()})
            status["completed_seeds"].append(seed)
            write_json(extension / "status.json", status)
            log("seed_complete", seed=seed, acceptance_report=str(report_path))
            del model
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        final = run_audit(root, SUPPLEMENT / "review", deep_cache=True)
        if final["errors"]:
            raise ValueError("Final three-seed acceptance failed: " + final["report_path"])
        status.update(status="complete", completed_at=timestamp(), final_acceptance=final["report_path"])
        write_json(extension / "status.json", status)
        log("extension_complete", final_acceptance=final["report_path"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        details = {"status": "failed", "time": timestamp(), "error": str(error), "traceback": traceback.format_exc()}
        path = SUPPLEMENT / "review" / ("seed_robustness_extension_failure_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
        write_json(path, details)
        log("extension_failed", error=str(error), failure_report=str(path))
        raise
