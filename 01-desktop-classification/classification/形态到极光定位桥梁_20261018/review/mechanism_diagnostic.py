"""Fixed-weight functional geometry-input interventions after completed legacy CV.

This diagnostic never trains, selects weights, tunes thresholds, or changes the
detector source. Zero/permuted features may be out of distribution. Sensitivity
is not causal or physical-vorticity evidence; insensitivity does not establish
that geometry is useless, because decoded features also bypass this branch.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import traceback
import uuid
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import numpy as np
import torch
import bridge_common as common
import transfer_engine as engine
import legacy39_cv as cv_engine
from snapshots.runtime import ProcessLock, atomic_json, model_state_hash, sha256, utc_now

PROTOCOL_PATH = ROOT / "review/mechanism_protocol.json"
VARIANTS = ["normal", "zero", "permute"]
TOLERANCE = {"coordinates_atol": 1e-4, "score_atol": 1e-6, "iou_atol": 1e-6}
LIMITS = (
    "Fixed-weight functional sensitivity, not causal proof or evidence of physical vorticity. "
    "Zero and spatial permutation can be out-of-distribution interventions. A decoded-feature "
    "bypass remains active; lack of effect does not prove geometry is useless. An effect does "
    "not establish semantic understanding. Historically seen 39-image internal OOF set; no "
    "new expert annotations or independent external events. Variants are never selected."
)


def tensor_sha(value):
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str(array.dtype).encode() + str(array.shape).encode() + array.tobytes()).hexdigest()


def spatial_permutation():
    generator = torch.Generator(device="cpu")
    generator.manual_seed(2026)
    return torch.randperm(56 * 56, generator=generator)


class GeometryInputHook:
    """A pre-hook returning a new input tuple, without in-place mutation."""
    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError("Unknown fixed diagnostic variant")
        self.variant = variant
        self.permutation = spatial_permutation()
        self.calls = 0
        self.last = None

    def __call__(self, module, arguments):
        if (len(arguments) != 1 or not isinstance(arguments[0], torch.Tensor)
                or arguments[0].ndim != 4 or tuple(arguments[0].shape[1:]) != (3, 56, 56)):
            raise RuntimeError("Expected geometry_adapter input [B,3,56,56]")
        value = arguments[0]
        if self.variant == "normal":
            changed = value
        elif self.variant == "zero":
            changed = torch.zeros_like(value)
        else:
            # Exactly one fixed 3136-index permutation for all three channels,
            # images, seeds, arms and folds. Channel marginals and per-location
            # channel tuples survive; alignment with the decoded bypass does not.
            index = self.permutation.to(value.device)
            changed = value.flatten(2).index_select(2, index).reshape_as(value)
        self.calls += 1
        self.last = {"variant": self.variant, "input_sha256": tensor_sha(value),
                     "intervened_input_sha256": tensor_sha(changed),
                     "permutation_sha256": tensor_sha(self.permutation) if self.variant == "permute" else None,
                     "input_channel_mean": value.detach().mean((0, 2, 3)).cpu().tolist(),
                     "intervened_channel_mean": changed.detach().mean((0, 2, 3)).cpu().tolist(),
                     "input_shape": list(value.shape)}
        return None if self.variant == "normal" else (changed,)


def fixture_check():
    """CPU-only hook equivalence, shared-channel permutation and state checks."""
    class Fixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.geometry_adapter = torch.nn.Conv2d(3, 2, 1, bias=True)
        def forward(self, x):
            return self.geometry_adapter(x)
    model = Fixture().eval()
    x = torch.arange(56 * 56, dtype=torch.float32).reshape(1, 1, 56, 56)
    x = torch.cat((x, x + 10000, x + 20000), dim=1)
    before_input = x.clone()
    before_state = model_state_hash(model)
    baseline = model(x)
    permutation = spatial_permutation()
    checks = {}
    for variant in VARIANTS:
        hook = GeometryInputHook(variant)
        direct = hook(model.geometry_adapter, (x,))
        if variant == "normal":
            assert direct is None
            expected_input = x
        elif variant == "zero":
            assert isinstance(direct, tuple) and len(direct) == 1
            expected_input = torch.zeros_like(x)
            torch.testing.assert_close(direct[0], expected_input, rtol=0, atol=0)
        else:
            expected_input = x.flatten(2).index_select(2, permutation).reshape_as(x)
            torch.testing.assert_close(direct[0], expected_input, rtol=0, atol=0)
            torch.testing.assert_close(torch.sort(direct[0].flatten(2)).values,
                                       torch.sort(x.flatten(2)).values, rtol=0, atol=0)
            assert torch.equal(direct[0][:, 1] - direct[0][:, 0], torch.full((1, 56, 56), 10000.))
            assert not torch.equal(direct[0], x)
        hook.calls = 0
        handle = model.geometry_adapter.register_forward_pre_hook(hook)
        try:
            actual = model(x)
        finally:
            handle.remove()
        torch.testing.assert_close(actual, model.geometry_adapter(expected_input), rtol=0, atol=0)
        if variant == "normal":
            torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
        assert hook.calls == 1
        assert model_state_hash(model) == before_state and torch.equal(x, before_input)
        assert not model.geometry_adapter._forward_pre_hooks
        checks[variant] = True
    assert torch.equal(spatial_permutation(), permutation)
    return {"status": "PASS", "variants": checks, "shared_channel_permutation": True,
            "channel_marginals_preserved": True, "no_inplace_input_or_model_change": True,
            "hook_removed": True, "permutation_sha256": tensor_sha(permutation),
            "cuda_context_requested": False, "real_images_used": 0, "optimizer_updates": 0}


def verify_file(row):
    path = Path(row["path"])
    if not path.is_file() or sha256(path) != row["sha256"]:
        raise RuntimeError("Pinned dependency or artifact changed: " + str(path))
    if "bytes" in row and path.stat().st_size != row["bytes"]:
        raise RuntimeError("Pinned artifact size changed: " + str(path))


def protocol_check():
    value = common.read_json(PROTOCOL_PATH)
    expected = {"schema_version": 1, "variants": VARIANTS, "permutation_seed": 2026,
                "seeds": [26, 42, 2026], "folds": 3, "images_per_seed_arm": 39,
                "expected_image_variant_records": 702, "final_optimizer_step": 600,
                "inference": {"score_threshold": .3, "nms_iou": .3, "iou_threshold": .5,
                              "matching": "maximum one-to-one cardinality then IoU; strict IoU>0.5"},
                "normal_reproduction_tolerance": TOLERANCE}
    for key, target in expected.items():
        if value.get(key) != target:
            raise RuntimeError("Fixed mechanism protocol changed: " + key)
    if value.get("diagnostic_script_sha256") != sha256(Path(__file__)):
        raise RuntimeError("Diagnostic source differs from its separate protocol signature")
    if value.get("training") is not False or value.get("variant_selection") is not False:
        raise RuntimeError("Only fixed-weight non-selective diagnostics are supported")
    for row in value["dependency_files"]:
        verify_file(row)
    required = {ROOT / "code/legacy39_cv.py", ROOT / "code/transfer_engine.py",
                ROOT / "code/bridge_common.py", ROOT / "snapshots/model.py", ROOT / "protocol_cv.json"}
    if not {str(p.resolve()) for p in required}.issubset({str(Path(r["path"]).resolve()) for r in value["dependency_files"]}):
        raise RuntimeError("Mechanism signature omits required frozen dependencies")
    return value


def completed_cv_inputs(protocol):
    run_dir = ROOT / "results/legacy39_cv"
    status = common.read_json(run_dir / "status.json")
    if (status.get("state") != "complete" or status.get("completed_optimizer_updates") != 10800
            or status.get("planned_optimizer_updates") != 10800):
        raise RuntimeError("Diagnostics require completed CV: all 10800 optimizer updates and 18 finals")
    binding_path = run_dir / "binding.json"
    binding_sha = sha256(binding_path)
    if binding_sha != protocol["pinned_cv_binding_sha256"] or status.get("binding_sha256") != binding_sha:
        raise RuntimeError("CV identity differs from the predeclared diagnostic experiment")
    binding = common.read_json(binding_path)
    payload = binding["payload"]
    if engine.digest_object(payload) != binding["payload_sha256"]:
        raise RuntimeError("CV binding payload digest differs")
    for section in ("files", "source_files", "inputs"):
        for row in payload[section]:
            verify_file(row)
    cv = common.read_json(ROOT / "protocol_cv.json")
    if cv != payload["protocol"] or cv["base_protocol"]["inference"] != protocol["inference"]:
        raise RuntimeError("Original CV protocol or fixed inference changed")
    records = common.read_json(ROOT / "data/legacy39.json")["records"]
    if engine.digest_object(records) != payload["records_sha256"]:
        raise RuntimeError("Original CV records changed")
    if len(records) != 39 or sum(len(r["boxes"]) for r in records) != 45:
        raise RuntimeError("The signed historical set must remain 39 images / 45 boxes")
    summary = common.read_json(run_dir / "summary.json")
    if summary.get("status") != "complete" or summary.get("binding_sha256") != binding_sha:
        raise RuntimeError("Original aggregate is not complete under this binding")
    verify_file(status["summary"])
    for row in summary["artifacts"]:
        verify_file(row)
    jobs, dependencies = [], [engine.bound_file(binding_path), engine.bound_file(run_dir / "status.json"),
                              engine.bound_file(run_dir / "summary.json")]
    for fold in range(3):
        dataset = cv_engine.fold_dataset(records, fold)
        for seed in protocol["seeds"]:
            directory = run_dir / f"fold_{fold}" / f"seed_{seed}"
            sub_path = directory / "run_binding.json"
            sub_sha = sha256(sub_path)
            sub = common.read_json(sub_path)
            expected_protocol = cv_engine.job_protocol(cv, seed)
            if (sub["payload_sha256"] != engine.digest_object(sub["payload"])
                    or sub["payload"]["parent_binding_sha256"] != binding_sha
                    or sub["payload"]["fold"] != fold or sub["payload"]["seed"] != seed
                    or sub["payload"]["protocol"] != expected_protocol
                    or sub["payload"]["train_ids"] != [r["id"] for r in dataset["train"]]
                    or sub["payload"]["test_ids"] != [r["id"] for r in dataset["test"]]
                    or sub["payload"].get("dev_ids") != []):
                raise RuntimeError("Subrun fold, seed, training data or protocol changed")
            lock = engine.verify_final_lock(directory, sub_sha)
            if len(lock["finals"]) != 2 or lock["inference"] != protocol["inference"]:
                raise RuntimeError("Exactly both fixed finals and thresholds must be locked")
            dependencies.extend([engine.bound_file(sub_path), engine.bound_file(directory / "final_lock.json")])
            for arm in expected_protocol["arms"]:
                final = next(f for f in lock["finals"] if f["arm"] == arm["name"])
                if final["completed_optimizer_steps"] != 600:
                    raise RuntimeError("A locked final is not the fixed 600th optimizer update")
                expected_final = (directory / "checkpoints" / arm["name"] / "final.pt").resolve()
                if Path(final["path"]).resolve() != expected_final:
                    raise RuntimeError("Final lock points outside its original fold/seed/arm")
                index = engine.verify_checkpoint_index(expected_final.parent)
                if index.get("final", {}).get("sha256") != final["sha256"]:
                    raise RuntimeError("Final checkpoint index differs from its lock")
                evaluation_dir = directory / "evaluation/test" / arm["name"]
                evaluation = common.read_json(evaluation_dir / "complete.json")
                if evaluation["final_lock_sha256"] != sha256(directory / "final_lock.json"):
                    raise RuntimeError("Original normal evaluation has a different final lock")
                for entry in evaluation["files"]:
                    verify_file(entry)
                dependencies.extend([engine.bound_file(final["path"]), engine.bound_file(evaluation_dir / "complete.json")])
                baselines = {}
                for record in dataset["test"]:
                    key = hashlib.sha256(record["id"].encode()).hexdigest()[:20]
                    path = evaluation_dir / (key + ".json")
                    baseline = common.read_json(path)
                    if (baseline["binding_sha256"] != sub_sha or baseline["final_sha256"] != final["sha256"]
                            or baseline["image_sha256"] != record["sha256"]
                            or baseline["ground_truth_boxes_native"] != record["boxes"]):
                        raise RuntimeError("Original normal evaluation identity changed")
                    baselines[record["id"]] = {"record": baseline, "file": engine.bound_file(path)}
                    dependencies.append(engine.bound_file(path))
                jobs.append({"fold": fold, "seed": seed, "arm": arm, "protocol": expected_protocol,
                             "dataset": dataset, "final": final, "binding_sha256": sub_sha,
                             "baselines": baselines})
    if len(jobs) != 18 or sum(len(j["dataset"]["test"]) for j in jobs) != 234:
        raise RuntimeError("Expected 18 final models and 234 held-out image/model evaluations")
    return jobs, dependencies, payload["runtime"]["device"]


def assert_cuda_idle():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise RuntimeError("Cannot establish CUDA exclusivity: " + result.stderr.strip())
    processes = []
    for row in csv.reader(io.StringIO(result.stdout)):
        if not row or not row[0].strip():
            continue
        try:
            pid = int(row[0].strip())
        except ValueError as exc:
            raise RuntimeError("Cannot interpret GPU compute-process inventory") from exc
        processes.append({"pid": pid, "process": row[1].strip(), "memory_mib": row[2].strip()})
    if any(row["pid"] != os.getpid() for row in processes):
        raise RuntimeError("CUDA compute process is active; diagnostics must not compete with training: " + json.dumps(processes))
    return processes


def max_difference(actual, expected):
    a, b = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise RuntimeError("Normal reproduction shape/count/nonfinite mismatch")
    return float(np.abs(a - b).max()) if a.size else 0.


def compare_normal(record, baseline):
    if any(record[k] != baseline[k] for k in ("tp", "fp", "fn", "gt_count")):
        raise RuntimeError("Normal reproduction changed TP/FP/FN counts")
    fields = ("x1", "y1", "x2", "y2")
    coordinate_error = max_difference([[p[k] for k in fields] for p in record["predictions_native"]],
                                      [[p[k] for k in fields] for p in baseline["predictions_native"]])
    score_error = max_difference([p["score"] for p in record["predictions_native"]],
                                 [p["score"] for p in baseline["predictions_native"]])
    iou_error = max_difference(record["iou_matrix"], baseline["iou_matrix"])
    if (coordinate_error > TOLERANCE["coordinates_atol"] or score_error > TOLERANCE["score_atol"]
            or iou_error > TOLERANCE["iou_atol"]):
        raise RuntimeError("Normal reproduction exceeds fixed numerical tolerance")
    return {"passed": True, "coordinates_max_abs_error": coordinate_error,
            "score_max_abs_error": score_error, "iou_max_abs_error": iou_error,
            "counts_identical": True, "tolerance": TOLERANCE}


def atomic_csv(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    temp = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        handle.write(stream.getvalue()); handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, path)


def run_diagnostic(protocol, device, attempt):
    # The caller holds the same global lock as the CV trainer. All final locks,
    # original evaluations and completion status are validated before CUDA use.
    jobs, dependencies, training_device = completed_cv_inputs(protocol)
    gpu_inventory = assert_cuda_idle() if device.type == "cuda" else None
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    directory = ROOT / "results/mechanism_diagnostic" / attempt
    payload = {"protocol_sha256": sha256(PROTOCOL_PATH), "script_sha256": sha256(__file__),
               "cv_binding_sha256": protocol["pinned_cv_binding_sha256"], "device": str(device),
               "torch": torch.__version__, "training_device": training_device,
               "dependencies": dependencies, "scope": LIMITS}
    if directory.exists():
        previous = common.read_json(directory / "binding.json")
        if previous["payload"] != payload or previous["payload_sha256"] != engine.digest_object(payload):
            raise RuntimeError("Diagnostic binding differs; previous output will not be overwritten")
        complete = common.read_json(directory / "complete.json")
        for row in complete["files"]:
            verify_file(row)
        return common.read_json(directory / "summary.json")
    directory.mkdir(parents=True, exist_ok=False)
    atomic_json(directory / "binding.json", {"created_utc": utc_now(), "payload": payload,
                                              "payload_sha256": engine.digest_object(payload)})
    engine.seed_all(2026)
    records, model_checks = [], []
    for job in jobs:
        model = engine.new_model(job["arm"], job["protocol"], device)
        saved = torch.load(job["final"]["path"], map_location="cpu", weights_only=False)
        engine.validate_resume(saved, job["arm"], job["protocol"]["training"], job["binding_sha256"],
                               job["dataset"]["train"], training_device)
        if saved["completed_optimizer_steps"] != 600:
            raise RuntimeError("Diagnostic cannot load an intermediate checkpoint")
        model.load_state_dict(saved["model"], strict=True)
        before = model_state_hash(model)
        if before != saved["model_state_sha256"]:
            raise RuntimeError("Model strict reload failed")
        del saved
        model.eval()
        for image in job["dataset"]["test"]:
            x = engine.record_image(image).unsqueeze(0).to(device)
            normal_comparison = None
            common_input_sha = None
            for variant in VARIANTS:
                hook = GeometryInputHook(variant)
                handle = model.geometry_adapter.register_forward_pre_hook(hook)
                try:
                    with torch.inference_mode():
                        output = model(x)
                finally:
                    handle.remove()
                if hook.calls != 1:
                    raise RuntimeError("Expected one geometry-adapter intervention per image")
                if common_input_sha is None:
                    common_input_sha = hook.last["input_sha256"]
                elif common_input_sha != hook.last["input_sha256"]:
                    raise RuntimeError("Interventions did not share the identical upstream geometry prediction")
                prediction224 = engine.decode_detections(output, score_threshold=.3, nms_iou=.3, topk=10)[0]
                native = engine.original_predictions(prediction224, image["width"], image["height"])
                match = engine.match_one_to_one(native, image["boxes"], threshold=.5)
                baseline = job["baselines"][image["id"]]
                record = {"seed": job["seed"], "arm": job["arm"]["name"], "held_out_fold": job["fold"],
                          "id": image["id"], "variant": variant, "date": image["date"], "group_id": image["group_id"],
                          "image_path": image["path"], "image_sha256": image["sha256"],
                          "width": image["width"], "height": image["height"],
                          "source_sha256": job["arm"]["sha256"], "final_sha256": job["final"]["sha256"],
                          "cv_binding_sha256": protocol["pinned_cv_binding_sha256"],
                          "subrun_binding_sha256": job["binding_sha256"], "model_state_sha256": before,
                          "mechanism_protocol_sha256": sha256(PROTOCOL_PATH), "mechanism_script_sha256": sha256(__file__),
                          "ground_truth_boxes_native": image["boxes"], "predictions_native": native,
                          "predictions_input224": prediction224, "intervention": hook.last,
                          "original_normal_record": baseline["file"], **match}
                if variant == "normal":
                    normal_comparison = compare_normal(record, baseline["record"])
                record["normal_reproduction"] = normal_comparison
                records.append(record)
        after = model_state_hash(model)
        if after != before or model.geometry_adapter._forward_pre_hooks:
            raise RuntimeError("Diagnostic changed model state or left a hook installed")
        model_checks.append({"fold": job["fold"], "seed": job["seed"], "arm": job["arm"]["name"],
                             "model_state_sha256_before": before, "model_state_sha256_after": after,
                             "unchanged": True, "held_out_images": len(job["dataset"]["test"]),
                             "final_sha256": job["final"]["sha256"]})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(json.dumps({"completed_models": len(model_checks), "total_models": 18,
                          "image_variant_records": len(records)}, ensure_ascii=False), flush=True)
    expected_keys = {(seed, arm, r["id"], variant) for seed in protocol["seeds"]
                     for arm in engine.SOURCE_SHA for r in common.read_json(ROOT / "data/legacy39.json")["records"]
                     for variant in VARIANTS}
    keys = [(r["seed"], r["arm"], r["id"], r["variant"]) for r in records]
    if len(records) != 702 or set(keys) != expected_keys or any(n != 1 for n in Counter(keys).values()):
        raise RuntimeError("Incomplete or duplicated 234-image/model x 3-variant coverage")
    metrics = []
    for seed in protocol["seeds"]:
        for arm in engine.SOURCE_SHA:
            normal = engine.pooled_metrics([r for r in records if r["seed"] == seed and r["arm"] == arm and r["variant"] == "normal"])
            for variant in VARIANTS:
                subset = [r for r in records if r["seed"] == seed and r["arm"] == arm and r["variant"] == variant]
                metric = engine.pooled_metrics(subset)
                metrics.append({"seed": seed, "arm": arm, "variant": variant, "images": len(subset), **metric,
                                "f1_minus_normal": metric["f1"] - normal["f1"],
                                **{k + "_minus_normal": metric[k] - normal[k] for k in ("tp", "fp", "fn")}})
    atomic_json(directory / "records.json", {"scope": LIMITS, "records": records})
    csv_rows = [{"seed": r["seed"], "arm": r["arm"], "variant": r["variant"], "fold": r["held_out_fold"],
                 "id": r["id"], "date": r["date"], "group_id": r["group_id"], "image_sha256": r["image_sha256"],
                 **{k: r[k] for k in ("tp", "fp", "fn", "gt_count")},
                 "predictions_native": json.dumps(r["predictions_native"], separators=(",", ":")),
                 "gt_boxes_native": json.dumps(r["ground_truth_boxes_native"], separators=(",", ":")),
                 "iou_matrix": json.dumps(r["iou_matrix"], separators=(",", ":")),
                 "normal_reproduction": json.dumps(r["normal_reproduction"], separators=(",", ":")),
                 "intervention": json.dumps(r["intervention"], separators=(",", ":")),
                 "source_sha256": r["source_sha256"], "final_sha256": r["final_sha256"],
                 "model_state_sha256": r["model_state_sha256"],
                 "original_normal_json": r["original_normal_record"]["path"],
                 "original_normal_json_sha256": r["original_normal_record"]["sha256"],
                 "cv_binding_sha256": r["cv_binding_sha256"],
                 "mechanism_protocol_sha256": r["mechanism_protocol_sha256"],
                 "mechanism_script_sha256": r["mechanism_script_sha256"]} for r in records]
    atomic_csv(directory / "source.csv", csv_rows)
    atomic_csv(directory / "seed_variant_metrics.csv", metrics)
    summary = {"status": "complete", "optimizer_updates": 0, "models": 18, "records": len(records),
               "oof_image_models": 234, "variants": VARIANTS, "seed_variant_metrics": metrics,
               "normal_reproduction_all_passed": all(r["normal_reproduction"]["passed"] for r in records),
               "model_state_checks": model_checks, "gpu_inventory_before_context": gpu_inventory,
               "source_cv_binding_sha256": protocol["pinned_cv_binding_sha256"],
               "mechanism_protocol_sha256": sha256(PROTOCOL_PATH), "mechanism_script_sha256": sha256(__file__),
               "thresholds": protocol["inference"], "scope_and_limits": LIMITS,
               "aggregation": "Pool TP/FP/FN over all 39 OOF images separately per seed/arm/variant; no fold-F1 averaging",
               "variant_selection": False, "training": False}
    atomic_json(directory / "summary.json", summary)
    files = [engine.bound_file(directory / name) for name in
             ("binding.json", "records.json", "source.csv", "seed_variant_metrics.csv", "summary.json")]
    atomic_json(directory / "complete.json", {"completed_utc": utc_now(), "files": files})
    atomic_json(ROOT / "results/mechanism_diagnostic/latest.json", {"directory": str(directory),
                "summary": engine.bound_file(directory / "summary.json"),
                "complete": engine.bound_file(directory / "complete.json")})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="CPU-only source/protocol and hook fixtures; no real images/GPU")
    mode.add_argument("--run", action="store_true", help="Only after complete original CV and all final locks; no optimization")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--attempt-id", default="default", help="Separate namespace preserving a prior failed attempt")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.attempt_id):
        raise ValueError("attempt-id must be a short path-free name")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    try:
        protocol = protocol_check()
        if args.check:
            report = {"status": "PASS", "mode": "CPU-only protocol/source/fixture check",
                      "protocol_sha256": sha256(PROTOCOL_PATH), "script_sha256": sha256(__file__),
                      "pinned_cv_binding_sha256": protocol["pinned_cv_binding_sha256"],
                      "fixtures": fixture_check(), "run_launched": False, "scope": LIMITS}
        else:
            with ProcessLock(ROOT):
                report = run_diagnostic(protocol, torch.device(args.device), args.attempt_id)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0
    except BaseException as exc:
        error = {"utc": utc_now(), "mode": "mechanism_diagnostic", "run_requested": args.run,
                 "training_requested": False, "error_type": type(exc).__name__, "message": str(exc),
                 "traceback": traceback.format_exc()}
        if args.run:
            atomic_json(ROOT / "results/errors" / ("mechanism_" + uuid.uuid4().hex + ".json"), error)
        print(json.dumps(error, ensure_ascii=False, indent=2), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
