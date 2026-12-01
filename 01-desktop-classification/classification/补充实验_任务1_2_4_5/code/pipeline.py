"""Execute tasks 1, 2, 4, 5 on the existing split; task 3 is excluded."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True

SUPPLEMENT = Path(__file__).resolve().parents[1]
PROJECT = SUPPLEMENT.parent
WORKSPACE = PROJECT.parent
DEFAULT_RESULTS = Path(r"D:\CodexExperiments\classification\20261014_tasks1245")


def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--phase", choices=("quick", "train", "post", "all"), default="all")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--microbatch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    args = parser.parse_args()
    results = args.output_root.resolve()
    results.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(results / "cache" / "matplotlib"))

    import numpy as np
    import torch
    from backbone_variants import VARIANTS
    from training import TrainConfig, run_suite, summarize_completed
    from map_evaluation import (
        imagefolder_records, load_checkpoint_model, parse_box_file,
        run_localization, run_threshold_scan, write_csv,
    )
    from robustness import run_robustness
    from complexity import measure_complexity
    from evaluation_checks import run_checks

    data = PROJECT / "data" / "Aurora-tscam调整后"
    loc_root = PROJECT / "data" / "Aurora" / "loc_test"
    boxes = PROJECT / "data" / "Aurora" / "box.txt"
    legacy = PROJECT / "VIT" / "result" / "p2_440_22" / "model_best.pth"
    difficulty = SUPPLEMENT / "labels" / "difficulty_manifest_ai.csv"
    negatives = SUPPLEMENT / "labels" / "strong_arc_negatives.csv"
    validation_records = imagefolder_records(data / "val", ["0", "1"])
    localization_records = parse_box_file(boxes, loc_root)
    assert len(validation_records) == 1095 and len(localization_records) == 39
    protocol = {
        "tasks": [1, 2, 4, 5], "skipped_tasks": [3],
        "data_split_policy": "Existing train/val retained by explicit user instruction; no resplitting or leakage remediation",
        "classification_data_root": str(data), "train_count": 4380, "validation_count": 1095,
        "localization_images": 39, "localization_boxes": 45,
        "localization_scope": "local 39-image diagnostic; not recovery of the paper's original 150-image experiment",
        "seeds": [26, 42, 2026], "epochs": args.epochs,
        "variants": list(VARIANTS), "effective_batch_size": 8,
        "microbatch_size": args.microbatch_size, "input": [1, 440, 440],
        "primary_localization_class": "fixed vortex class 1; classifier-gated metrics reported separately",
        "heatmap_threshold": 0.2, "iou_threshold": 0.5, "iou_comparison": ">",
        "threshold_scan": "descriptive fixed grid; no test-set optimum presented as validated performance",
        "scene_labels": "AI visual screening, exploratory, not expert annotation",
        "robustness_anchor_seed": 26,
        "legacy_checkpoint": str(legacy), "results_root": str(results),
        "python": sys.executable,
    }
    protocol_path = results / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Existing results use a different protocol; use a new output directory")
    atomic_json(protocol_path, protocol)
    atomic_json(SUPPLEMENT / "protocol.json", protocol)
    status_path = results / "pipeline_status.json"
    state = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {"started_at": timestamp(), "stages": {}}
    state.update(status="running", phase=args.phase, pid=os.getpid(), updated_at=timestamp())

    def save_state():
        state["updated_at"] = timestamp()
        atomic_json(status_path, state)
        atomic_json(SUPPLEMENT / "pipeline_status.json", state)

    def report():
        try:
            from report_results import generate_report
            generate_report(results, SUPPLEMENT / "reports", protocol)
            state.pop("report_error", None)
        except ImportError:
            print("Report generator pending; numerical results remain saved", flush=True)
        except Exception as error:
            state["report_error"] = {"error": str(error), "traceback": traceback.format_exc()}
            print("Report generation needs repair: " + str(error), flush=True)

    @contextmanager
    def stage(name):
        state["active_stage"] = name
        state["stages"][name] = {"status": "running", "started_at": timestamp()}
        save_state()
        print("STAGE " + name, flush=True)
        try:
            yield
            state["stages"][name].update(status="complete", completed_at=timestamp())
            gc.collect()
            torch.cuda.empty_cache()
            save_state()
            report()
            save_state()
        except BaseException as error:
            state["status"] = "failed"
            state["stages"][name].update(status="failed", error=str(error), traceback=traceback.format_exc())
            save_state()
            raise

    def already_complete(name):
        return state["stages"].get(name, {}).get("status") == "complete"

    def sample():
        generator = torch.Generator(device="cuda").manual_seed(26)
        return torch.rand((1, 1, 440, 440), device="cuda", generator=generator)

    def evaluate_checkpoint(checkpoint, destination, include_robustness=False, predicted_diagnostic=False):
        model, classes, load_report = load_checkpoint_model(PROJECT, checkpoint, "cuda", classes=["0", "1"], for_localization=True)
        tensor = sample()
        run_checks(destination / "evaluation_checks.json", PROJECT, model=model, sample_tensor=tensor)
        fixed = destination / "localization_fixed_vortex"
        run_localization(model, localization_records, fixed, "cuda", class_strategy="fixed", target_class=1,
                         checkpoint_report=load_report, batch_size=1)
        run_checks(destination / "localization_audit.json", PROJECT, localization_output=fixed, expected_images=39)
        run_threshold_scan(fixed / "cache", destination / "sensitivity")
        if predicted_diagnostic:
            run_localization(model, localization_records, destination / "localization_predicted_class_diagnostic", "cuda",
                             class_strategy="predicted", checkpoint_report=load_report, batch_size=1)
        if include_robustness:
            run_robustness(model, validation_records, localization_records, destination / "robustness", "cuda",
                           classes=classes, batch_size=args.eval_batch_size, loc_batch_size=1,
                           checkpoint_report=load_report, difficulty_manifest=difficulty, seed=26)
            with negatives.open(encoding="utf-8-sig", newline="") as handle:
                negative_labels = list(csv.DictReader(handle))
            negative_records = []
            for row in negative_labels:
                path = Path(row["path"]).resolve()
                assert path.parent.name == "0" and path.parent.parent == (data / "val").resolve()
                negative_records.append({"filename": path.name, "path": str(path), "boxes": [], "negative_class_label": 0})
            run_localization(model, negative_records, destination / "strong_arc_negative_diagnostic", "cuda",
                             class_strategy="fixed", target_class=1, checkpoint_report=load_report, batch_size=1)
        measure_complexity(model, tensor, destination / "complexity", name=destination.name,
                           checkpoint_report=load_report, warmup=20, repetitions=100)
        del model, tensor
        gc.collect()
        torch.cuda.empty_cache()

    save_state()
    try:
        if args.phase in {"quick", "train", "all"}:
            preflight_path = results / "training_preflight.json"
            checked_files = [Path(__file__).with_name(name) for name in (
                "backbone_variants.py", "training.py", "training_checks.py")]
            checked_files.append(PROJECT / "VIT" / "models" / "Deit.py")
            checked_hashes = {str(path.resolve()): sha256(path) for path in checked_files}
            previous = json.loads(preflight_path.read_text(encoding="utf-8")) if preflight_path.exists() else {}
            if not previous.get("passed") or previous.get("checked_source_sha256") != checked_hashes:
                with stage("training_preflight"):
                    from training_checks import run_checks as training_run_checks
                    preflight = training_run_checks(device="cpu")
                    assert preflight.get("passed") is True
                    preflight["checked_source_sha256"] = checked_hashes
                    atomic_json(preflight_path, preflight)
        if args.phase in {"quick", "all"} and not already_complete("legacy_checkpoint_diagnostics"):
            with stage("legacy_checkpoint_diagnostics"):
                evaluate_checkpoint(legacy, results / "legacy", include_robustness=True, predicted_diagnostic=True)
        if args.phase in {"train", "all"} and not already_complete("structural_training_12_runs"):
            with stage("structural_training_12_runs"):
                config = TrainConfig(data_root=str(data), output_dir=str(results / "training"), epochs=args.epochs,
                    batch_size=8, microbatch_size=args.microbatch_size, amp=True, device="cuda:0", resume=True)
                run_suite(config, seeds=(26, 42, 2026), variants=VARIANTS)
        if args.phase in {"post", "all"}:
            for seed in (26, 42, 2026):
                name = "trained_spatial_channel_seed_{}".format(seed)
                if not already_complete(name):
                    with stage(name):
                        checkpoint = results / "training" / "spatial_channel" / ("seed_{:04d}".format(seed)) / "best.pt"
                        if not checkpoint.exists():
                            checkpoint = checkpoint.with_name("best.pth")
                        if not checkpoint.exists():
                            raise FileNotFoundError("Completed training checkpoint missing: " + str(checkpoint))
                        evaluate_checkpoint(checkpoint, results / "new_models" / name, include_robustness=(seed == 26))
            if not already_complete("structural_complexity"):
                with stage("structural_complexity"):
                    tensor = sample()
                    for variant in VARIANTS:
                        checkpoint = results / "training" / variant / "seed_0026" / "best.pt"
                        if not checkpoint.exists():
                            checkpoint = checkpoint.with_name("best.pth")
                        model, _classes, load_report = load_checkpoint_model(PROJECT, checkpoint, "cuda", classes=["0", "1"])
                        measure_complexity(model, tensor, results / "structural_complexity" / variant,
                            include_localization=False, name=variant, checkpoint_report=load_report)
                        del model
                        gc.collect()
                        torch.cuda.empty_cache()
                    del tensor
            summarize_completed(results / "training")
        if args.phase == "all":
            state.update(status="complete", completed_at=timestamp(), active_stage=None)
        else:
            state.update(status="phase_complete", completed_phase=args.phase, active_stage=None)
        report()
        if state.get("report_error"):
            state["status"] = "report_needs_repair"
        save_state()
    except BaseException:
        report()
        raise


if __name__ == "__main__":
    main()
