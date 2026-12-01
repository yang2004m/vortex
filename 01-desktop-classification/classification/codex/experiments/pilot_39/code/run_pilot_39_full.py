"""Integrity launcher for PILOT-39-FULL / P0-1B legacy diagnostic."""

from __future__ import print_function

import csv
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from integrity import (
    IntegrityError,
    artifact_manifest,
    compare_hash_manifests,
    format_git_state,
    git_state,
    hash_manifest,
    safe_output_path,
    sha256_file,
    validate_git_state,
    write_json,
)


EXPECTED_HASHES = {
    "VIT/models/Deit.py": "92D595DD3D5B4193273A5462A481CC795D13C6E0567FD76EA4310A227E8C14DE",
    "VIT/result/p2_440_22/model_best.pth": "F82099D596DD2F74B73EB4949AAE4602B195E83A7C0E47E4D920043AECE1C4E5",
    "data/Aurora/box.txt": "35A68BA6B0D642D869A579427247672412D5C7FCEF71ABE4CA7A9A1CCAA842C4",
}
EXPECTED_EXISTING_TEST_COUNT = 23
EXPECTED_FULL_TEST_COUNT = 9
EXPECTED_FROZEN_CODE_HASHES = {
    "experiment_code::extract_four_maps.py": "01E874E97FAB69AD1CDA0217699D6C2B6B65D5AB02979D911AA63D7D7BC75814",
    "experiment_code::integrity.py": "A6E73056930A741B3E49392B6DBE71B2EF3E631CDE07C8961412D14ED9814EEB",
    "experiment_code::localization_protocol.py": "60D13FCB274361E9E0A4D25D12A272D31F9BFB85963F27D88928E8CC2407BD9B",
    "experiment_code::runtime_bootstrap.py": "085A552F7BE4ACCC227D5A21D34E928625732B6A4B942A085D1DDCE4E1EF9135",
    "experiment_code::smoke_worker.py": "4B47C8B47420397F804EF2230EEECEF5ABF59214B54605D090C13E272AF9CFE9",
}
_FINALIZER_CONTEXT = None


def validate_full_parent(full_root):
    root = Path(full_root).resolve()
    if not root.is_dir():
        raise IntegrityError("outputs/full parent must already exist")
    entries = list(root.iterdir())
    if entries:
        raise IntegrityError(
            "outputs/full contains an existing or unknown entry: {}".format(
                [str(path) for path in entries]
            )
        )
    return root


def create_unique_timestamp_directory(full_root, timestamp):
    root = Path(full_root).resolve()
    target = (root / timestamp).resolve()
    if target.parent != root:
        raise IntegrityError("Timestamp output must be a direct child of outputs/full")
    if target.exists():
        raise IntegrityError("Timestamp output already exists")
    target.mkdir(parents=False, exist_ok=False)
    return target


def parse_annotation_manifest(box_path):
    records = []
    with Path(box_path).open("r", encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            fields = stripped.split()
            if len(fields) < 5 or (len(fields) - 1) % 4 != 0:
                raise IntegrityError("Invalid annotation line {}".format(line_number))
            records.append(
                {
                    "line_number": line_number,
                    "filename": fields[0],
                    "gt_count": (len(fields) - 1) // 4,
                }
            )
    return records


def build_dataset_manifest(project_root):
    project_root = Path(project_root).resolve()
    loc_root = project_root / "data" / "Aurora" / "loc_test"
    box_path = project_root / "data" / "Aurora" / "box.txt"
    records = parse_annotation_manifest(box_path)
    files = sorted([path for path in loc_root.iterdir() if path.is_file()], key=lambda p: p.name)
    if len(files) != 39 or len(records) != 39:
        raise IntegrityError("Expected exactly 39 files and 39 annotation records")
    if any(path.suffix.lower() != ".jpg" for path in files):
        raise IntegrityError("loc_test contains a non-JPG or unexpected file")
    annotation_names = [record["filename"] for record in records]
    if len(set(name.lower() for name in annotation_names)) != 39:
        raise IntegrityError("Annotation filenames are duplicated")
    file_names = [path.name for path in files]
    if set(name.lower() for name in annotation_names) != set(name.lower() for name in file_names):
        raise IntegrityError("Image and annotation filename sets do not match")
    gt_count = sum(record["gt_count"] for record in records)
    single_count = sum(record["gt_count"] == 1 for record in records)
    multi_count = sum(record["gt_count"] >= 2 for record in records)
    if gt_count != 45 or single_count != 34 or multi_count != 5:
        raise IntegrityError("Expected GT distribution 45 total, 34 single, 5 multi")
    return {
        "loc_root": str(loc_root),
        "box_path": str(box_path),
        "image_count": len(files),
        "annotation_record_count": len(records),
        "gt_count": gt_count,
        "single_gt_image_count": single_count,
        "multi_gt_image_count": multi_count,
        "ordered_records": records,
        "image_paths": [str(loc_root / record["filename"]) for record in records],
        "set_match": True,
        "duplicate_annotation_name_count": 0,
        "unexpected_file_count": 0,
    }


def required_paths(project_root, pilot_root, dataset_manifest):
    project_root = Path(project_root).resolve()
    pilot_root = Path(pilot_root).resolve()
    named = []
    for relative in EXPECTED_HASHES:
        named.append((relative, project_root / Path(relative)))
    for index, image_path in enumerate(dataset_manifest["image_paths"], 1):
        filename = Path(image_path).name
        named.append(("loc_image_{:02d}::{}".format(index, filename), Path(image_path)))
    for root_name, root in (
        ("experiment_code", pilot_root / "code"),
        ("experiment_tests", pilot_root / "tests"),
    ):
        for path in sorted(root.rglob("*.py")):
            logical = "{}::{}".format(root_name, path.relative_to(root).as_posix())
            named.append((logical, path))
    return named


def validate_expected_hashes(manifest):
    for logical_name, expected in EXPECTED_HASHES.items():
        actual = manifest.get(logical_name, {}).get("sha256")
        if actual != expected:
            raise IntegrityError(
                "{} expected SHA256 {} but got {}".format(logical_name, expected, actual)
            )
    for logical_name, expected in EXPECTED_FROZEN_CODE_HASHES.items():
        actual = manifest.get(logical_name, {}).get("sha256")
        if actual != expected:
            raise IntegrityError(
                "Frozen smoke code {} expected SHA256 {} but got {}".format(
                    logical_name, expected, actual
                )
            )


def configure_environment(pilot_root, timestamp, phase):
    runtime_root = Path(pilot_root) / "temporary" / ("full_{}_{}".format(phase, timestamp))
    runtime_root.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    cache_names = {
        "TEMP": "temp",
        "TMP": "temp",
        "MPLCONFIGDIR": "matplotlib",
        "TORCH_HOME": "torch_home",
        "TORCH_EXTENSIONS_DIR": "torch_extensions",
        "CUDA_CACHE_PATH": "cuda_cache",
        "XDG_CACHE_HOME": "xdg_cache",
        "NUMBA_CACHE_DIR": "numba_cache",
    }
    created = set()
    for variable, name in cache_names.items():
        path = runtime_root / name
        if path not in created:
            path.mkdir(parents=True, exist_ok=False)
            created.add(path)
        environment[variable] = str(path)
    return environment, runtime_root


def parse_test_count(output):
    matches = re.findall(r"Ran\s+(\d+)\s+tests?", output)
    if not matches:
        raise RuntimeError("Could not parse unittest count")
    return int(matches[-1])


def run_test_group(command, cwd, environment, expected_count):
    process = subprocess.run(
        command,
        cwd=str(cwd),
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout = process.stdout.decode("utf-8", errors="replace")
    stderr = process.stderr.decode("utf-8", errors="replace")
    combined = stdout + stderr
    count = parse_test_count(combined)
    passed = process.returncode == 0 and count == expected_count and "OK" in combined
    return {
        "command": command,
        "returncode": process.returncode,
        "count": count,
        "expected_count": expected_count,
        "passed": passed,
        "stdout": stdout,
        "stderr": stderr,
    }


def run_all_tests(pilot_root, timestamp):
    tests_root = Path(pilot_root) / "tests"
    environment, runtime_root = configure_environment(pilot_root, timestamp, "tests")
    existing_modules = [
        "test_box_parser",
        "test_integrity",
        "test_map_sources",
        "test_matching",
        "test_postprocess",
    ]
    existing_command = [sys.executable, "-B", "-m", "unittest", "-v"] + existing_modules
    full_command = [
        sys.executable,
        "-B",
        "-m",
        "unittest",
        "discover",
        "-s",
        str(tests_root),
        "-p",
        "test_full_*.py",
        "-v",
    ]
    existing = run_test_group(
        existing_command,
        tests_root,
        environment,
        EXPECTED_EXISTING_TEST_COUNT,
    )
    if not existing["passed"]:
        raise RuntimeError("Existing smoke test suite failed")
    full = run_test_group(
        full_command,
        pilot_root,
        environment,
        EXPECTED_FULL_TEST_COUNT,
    )
    if not full["passed"]:
        raise RuntimeError("New full test suite failed")
    return {
        "existing_tests_passed": True,
        "existing_test_count": existing["count"],
        "full_tests_passed": True,
        "full_test_count": full["count"],
        "total_tests_passed": True,
        "total_test_count": existing["count"] + full["count"],
        "runtime_root": str(runtime_root.resolve()),
        "existing": existing,
        "full": full,
    }


def write_text_exclusive(path, text):
    target = Path(path)
    if target.exists():
        raise IntegrityError("Refusing to overwrite {}".format(target))
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _csv_row_count(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return len(list(csv.DictReader(handle)))


def validate_final_outputs(output_dir, summary):
    root = Path(output_dir).resolve()
    required = [
        "run_manifest.json",
        "environment.json",
        "git_status_before.txt",
        "git_status_after.txt",
        "input_hashes_before.json",
        "input_hashes_after.json",
        "summary_metrics.csv",
        "per_image_metrics.csv",
        "per_image_per_map_metrics.csv",
        "predicted_boxes.json",
        "matching_details.json",
        "checkpoint_load_report.json",
        "diagnostic_counts_by_map.csv",
        "metrics_by_gt_multiplicity.csv",
        "m2_m3_gt_transitions.csv",
        "pairwise_per_image_differences.csv",
        "classification_prediction_summary.json",
        "attention_summaries.jsonl",
        "full_result_summary.json",
        "worker_completion.json",
        "worker_stdout.txt",
        "worker_stderr.txt",
        "existing_tests.txt",
        "full_tests.txt",
    ]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise IntegrityError("Required final outputs are missing: {}".format(missing))
    row_counts = {
        "summary_metrics.csv": 4,
        "per_image_metrics.csv": 39,
        "per_image_per_map_metrics.csv": 156,
        "diagnostic_counts_by_map.csv": 4,
        "metrics_by_gt_multiplicity.csv": 8,
        "m2_m3_gt_transitions.csv": 45,
        "pairwise_per_image_differences.csv": 234,
    }
    for name, expected in row_counts.items():
        actual = _csv_row_count(root / name)
        if actual != expected:
            raise IntegrityError(
                "{} has {} rows, expected {}".format(name, actual, expected)
            )
    visual_counts = {
        "heatmap": len(list(root.glob("[0-9][0-9]_*/*_heatmap.png"))),
        "binary": len(list(root.glob("[0-9][0-9]_*/*_binary.png"))),
        "boxes": len(list(root.glob("[0-9][0-9]_*/*_boxes.png"))),
    }
    if visual_counts != {"heatmap": 156, "binary": 156, "boxes": 156}:
        raise IntegrityError("Visualization counts are invalid: {}".format(visual_counts))
    image_directories = [
        path
        for path in root.iterdir()
        if path.is_dir() and re.match(r"^[0-9]{2}_", path.name)
    ]
    if len(image_directories) != 39:
        raise IntegrityError("Expected exactly 39 per-image output directories")
    predicted_payload = json.loads(
        (root / "predicted_boxes.json").read_text(encoding="utf-8")
    )
    matching_payload = json.loads(
        (root / "matching_details.json").read_text(encoding="utf-8")
    )
    expected_prediction_count = sum(
        int(row["prediction_count"]) for row in summary["summary_rows"]
    )
    if len(predicted_payload.get("predicted_boxes", [])) != expected_prediction_count:
        raise IntegrityError("predicted_boxes.json count does not match summary")
    if len(matching_payload.get("matching_details", [])) != 156:
        raise IntegrityError("matching_details.json must contain 156 image-map records")
    if len((root / "attention_summaries.jsonl").read_text(encoding="utf-8").splitlines()) != 39:
        raise IntegrityError("attention_summaries.jsonl must contain 39 records")
    return {
        "required_file_count": len(required),
        "csv_row_counts": row_counts,
        "visual_counts": visual_counts,
        "image_directory_count": len(image_directories),
        "predicted_box_count": expected_prediction_count,
        "matching_detail_count": 156,
        "attention_summary_count": 39,
    }


def emergency_finalize(context, uncaught_error):
    """Best-effort failure records for any exception after timestamp creation."""
    if not context or context.get("normal_finalization_complete"):
        return
    output_dir = Path(context["output_dir"])
    project_root = Path(context["project_root"])
    errors = []

    def attempt(label, callback):
        try:
            callback()
        except Exception as error:
            errors.append("{}: {}".format(label, error))

    def write_missing_text(name, text_value):
        path = output_dir / name
        if not path.exists():
            write_text_exclusive(path, text_value)

    def write_missing_json(name, payload):
        path = output_dir / name
        if not path.exists():
            write_json(path, payload)

    attempt(
        "worker_stdout",
        lambda: write_missing_text("worker_stdout.txt", context.get("worker_stdout", "")),
    )
    attempt(
        "worker_stderr",
        lambda: write_missing_text(
            "worker_stderr.txt",
            context.get("worker_stderr", "")
            + ("\nUNCAUGHT: {}\n".format(uncaught_error) if uncaught_error else ""),
        ),
    )

    def collect_git_after():
        state = git_state(project_root)
        write_missing_text("git_status_after.txt", format_git_state(state))

    attempt("git_status_after", collect_git_after)

    def collect_hashes_after():
        manifest = hash_manifest(context["named_paths"])
        write_missing_json("input_hashes_after.json", manifest)

    attempt("input_hashes_after", collect_hashes_after)

    report_path = Path(context["report_path"])
    if not report_path.exists():
        attempt(
            "failure_report",
            lambda: write_text_exclusive(
                report_path,
                "# PILOT-39-FULL 失败报告\n\n状态：**failed**。\n\n错误：`{}`\n\n未删除任何部分输出。\n".format(
                    uncaught_error or "launcher finalization failure"
                ),
            ),
        )

    def write_failure_status():
        write_missing_json(
            "run_status.json",
            {
                "status": "failed",
                "launcher_error": uncaught_error or "uncaught finalization error",
                "finalizer_errors": errors,
                "training_count": 0,
                "completed_image_count": len(
                    list(output_dir.glob("[0-9][0-9]_*/image_result.json"))
                ),
                "existing_tests_passed": context["test_summary"]["existing_tests_passed"],
                "existing_test_count": context["test_summary"]["existing_test_count"],
                "full_tests_passed": context["test_summary"]["full_tests_passed"],
                "full_test_count": context["test_summary"]["full_test_count"],
                "total_tests_passed": context["test_summary"]["total_tests_passed"],
                "total_test_count": context["test_summary"]["total_test_count"],
            },
        )

    attempt("run_status", write_failure_status)
    attempt(
        "artifact_manifest",
        lambda: write_missing_json("artifact_manifest.json", artifact_manifest(output_dir)),
    )


def markdown_report(status, summary, test_summary, integrity_ok, integrity_differences, output_dir):
    lines = [
        "# PILOT-39-FULL 结果报告",
        "",
        "实验：`PILOT-39-FULL / P0-1B LEGACY SUBSET DIAGNOSTIC`",
        "",
        "状态：**{}**。".format(status),
        "",
        "本实验是39张legacy定位子集的探索性固定协议诊断，不是论文Table I/Table II复现，不是150张正式定位实验，也不形成正式性能结论。",
        "",
        "## 执行与测试",
        "",
        "- existing_tests_passed：{}（{}项）".format(test_summary["existing_tests_passed"], test_summary["existing_test_count"]),
        "- full_tests_passed：{}（{}项）".format(test_summary["full_tests_passed"], test_summary["full_test_count"]),
        "- total_tests_passed：{}（{}项）".format(test_summary["total_tests_passed"], test_summary["total_test_count"]),
        "- integrity_ok：{}".format(integrity_ok),
        "- integrity_differences：{}".format(integrity_differences),
        "- 输出目录：`{}`".format(output_dir),
        "",
    ]
    if summary:
        lines.extend(
            [
                "- 图片：{}".format(summary["image_count"]),
                "- 标注记录：{}".format(summary["annotation_record_count"]),
                "- GT：{}".format(summary["gt_count"]),
                "- backbone forward：{}".format(summary["forward_count"]),
                "- 训练次数：{}".format(summary["training_count"]),
                "- heatmap/binary/boxes可视化：{}".format(summary["visualization_count"]),
                "- 设备：{}".format(summary["device"]),
                "- worker耗时：{:.3f}秒".format(summary["elapsed_seconds"]),
                "",
                "## 四种map汇总",
                "",
                "| Map | Pred | TP | FP | FN | Precision | Recall | F1 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in summary["summary_rows"]:
            lines.append(
                "| {map} | {prediction_count} | {tp} | {fp} | {fn} | {precision:.6f} | {recall:.6f} | {f1:.6f} |".format(
                    **row
                )
            )
        lines.extend(
            [
                "",
                "## 异常框与FP面积统计",
                "",
                "| Map | Zero pred images | Zero TP images | Full-frame | Border-touch | FP≤10 | FP≤50 | FP≤100 | FP≤500 | FP≤1000 | FP>5000 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in summary["diagnostic_rows"]:
            lines.append(
                "| {map} | {zero_prediction_image_count} | {zero_tp_image_count} | {full_frame_box_count} | {border_touch_box_count} | {fp_area_le_10} | {fp_area_le_50} | {fp_area_le_100} | {fp_area_le_500} | {fp_area_le_1000} | {fp_area_gt_5000} |".format(
                    **row
                )
            )
        lines.extend(
            [
                "",
                "## 单GT与多GT",
                "",
                "| Map | Group | Images | GT | Pred | TP | FP | FN | Precision | Recall | F1 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in summary["group_rows"]:
            lines.append(
                "| {map} | {gt_group} | {image_count} | {gt_count} | {prediction_count} | {tp} | {fp} | {fn} | {precision:.6f} | {recall:.6f} | {f1:.6f} |".format(
                    **row
                )
            )
        transitions = summary["transition_counts"]
        classification = summary["classification_summary"]
        lines.extend(
            [
                "",
                "## M2→M3逐GT变化",
                "",
                "- hit→hit：{}".format(transitions["hit_to_hit"]),
                "- M2命中但M3丢失：{}".format(transitions["hit_to_miss"]),
                "- M3新增命中：{}".format(transitions["miss_to_hit"]),
                "- miss→miss：{}".format(transitions["miss_to_miss"]),
                "",
                "## 分类预测",
                "",
                "- vortex：{}张".format(classification["vortex_count"]),
                "- non_vortex：{}张".format(classification["non_vortex_count"]),
                "",
                "完整45行逐GT变化及234行两两逐图差异见输出CSV。",
                "",
            ]
        )
    lines.extend(
        [
            "## 解释边界",
            "",
            "所有小框、细长框、触边框和全画面框均按冻结协议保留。本报告只描述legacy 39张子集，不能与论文表格直接比较，也不授权自动开始任何后续实验。",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    global _FINALIZER_CONTEXT
    pilot_root = CODE_DIR.parent
    project_root = pilot_root.parents[2]
    full_root = (pilot_root / "outputs" / "full").resolve()
    reports_root = (pilot_root / "reports").resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    # Tests run before timestamp output creation and before any checkpoint/model load.
    state_before = git_state(project_root)
    validate_git_state(state_before)
    validate_full_parent(full_root)
    dataset_manifest = build_dataset_manifest(project_root)
    named_paths = required_paths(project_root, pilot_root, dataset_manifest)
    hashes_before = hash_manifest(named_paths)
    validate_expected_hashes(hashes_before)
    test_summary = run_all_tests(pilot_root, timestamp)
    state_after_tests = git_state(project_root)
    validate_git_state(state_after_tests)
    hashes_after_tests = hash_manifest(named_paths)
    tests_hash_ok, tests_hash_differences = compare_hash_manifests(
        hashes_before, hashes_after_tests
    )
    if not tests_hash_ok:
        raise IntegrityError(
            "Inputs changed during tests: {}".format(tests_hash_differences)
        )

    # Recheck the parent after tests, then create exactly one unique direct child.
    validate_full_parent(full_root)
    output_dir = create_unique_timestamp_directory(full_root, timestamp)
    report_path = reports_root / ("PILOT_39_FULL_RESULT_{}.md".format(timestamp))
    _FINALIZER_CONTEXT = {
        "output_dir": str(output_dir),
        "report_path": str(report_path),
        "project_root": str(project_root),
        "named_paths": named_paths,
        "hashes_before": hashes_before,
        "test_summary": test_summary,
        "worker_stdout": "",
        "worker_stderr": "",
        "normal_finalization_complete": False,
    }
    immediate_entries = list(full_root.iterdir())
    if len(immediate_entries) != 1 or immediate_entries[0].resolve() != output_dir:
        raise IntegrityError(
            "outputs/full changed between validation and timestamp creation"
        )
    if report_path.exists():
        raise IntegrityError("Result report timestamp already exists")
    print("PILOT39_FULL_OUTPUT_DIR={}".format(output_dir), flush=True)

    worker_path = CODE_DIR / "pilot_39_full_worker.py"
    worker_command = [
        sys.executable,
        "-B",
        str(worker_path),
        "--output-dir",
        str(output_dir),
        "--report-path",
        str(report_path),
        "--device",
        "cuda",
    ]
    run_manifest = {
        "experiment": "PILOT-39-FULL / P0-1B LEGACY SUBSET DIAGNOSTIC",
        "timestamp": timestamp,
        "project_root": str(project_root.resolve()),
        "pilot_root": str(pilot_root.resolve()),
        "output_dir": str(output_dir),
        "report_path": str(report_path),
        "dataset": dataset_manifest,
        "checkpoint": "VIT/result/p2_440_22/model_best.pth",
        "checkpoint_sha256": EXPECTED_HASHES["VIT/result/p2_440_22/model_best.pth"],
        "checkpoint_load": "strict=True; no key rewrite; no fallback",
        "maps": list(("M0_SAF_only", "M1_SA_x_SAF", "M2_PSA_only", "M3_PSA_x_SAF")),
        "protocol": {
            "predicted_class": True,
            "input_size": [440, 440],
            "minmax_stage": "after each final map",
            "threshold": 0.2,
            "threshold_comparison": ">=",
            "connectivity": 8,
            "minimum_component_area_pixels": 1,
            "keep_all_components": True,
            "read_all_gt": True,
            "iou_condition": ">0.5",
            "matching": "maximum cardinality; maximum total IoU; deterministic tie-break",
        },
        "training_count": 0,
        "expected_forward_count": 39,
        "expected_visualization_count": 468,
        "tests": {
            "existing_tests_passed": test_summary["existing_tests_passed"],
            "existing_test_count": test_summary["existing_test_count"],
            "full_tests_passed": test_summary["full_tests_passed"],
            "full_test_count": test_summary["full_test_count"],
            "total_tests_passed": test_summary["total_tests_passed"],
            "total_test_count": test_summary["total_test_count"],
        },
        "worker_command": worker_command,
    }

    write_json(safe_output_path(output_dir, "run_manifest.json"), run_manifest)
    write_text_exclusive(
        safe_output_path(output_dir, "git_status_before.txt"),
        format_git_state(state_after_tests),
    )
    write_json(safe_output_path(output_dir, "input_hashes_before.json"), hashes_before)
    write_text_exclusive(
        safe_output_path(output_dir, "existing_tests.txt"),
        test_summary["existing"]["stdout"] + test_summary["existing"]["stderr"],
    )
    write_text_exclusive(
        safe_output_path(output_dir, "full_tests.txt"),
        test_summary["full"]["stdout"] + test_summary["full"]["stderr"],
    )

    worker_returncode = None
    worker_stdout = ""
    worker_stderr = ""
    launcher_error = None
    start_time = time.time()
    runtime_root = None

    try:
        worker_environment, runtime_root = configure_environment(
            pilot_root, timestamp, "runtime"
        )
        process = subprocess.run(
            worker_command,
            cwd=str(pilot_root),
            env=worker_environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        worker_returncode = process.returncode
        worker_stdout = process.stdout.decode("utf-8", errors="replace")
        worker_stderr = process.stderr.decode("utf-8", errors="replace")
        _FINALIZER_CONTEXT["worker_stdout"] = worker_stdout
        _FINALIZER_CONTEXT["worker_stderr"] = worker_stderr
        if worker_returncode != 0:
            raise RuntimeError("Full worker exited with code {}".format(worker_returncode))
    except Exception as error:
        launcher_error = "{}: {}".format(type(error).__name__, error)
        if not worker_stderr:
            worker_stderr = traceback.format_exc()
        _FINALIZER_CONTEXT["worker_stdout"] = worker_stdout
        _FINALIZER_CONTEXT["worker_stderr"] = worker_stderr

    write_text_exclusive(
        safe_output_path(output_dir, "worker_stdout.txt"), worker_stdout
    )
    write_text_exclusive(
        safe_output_path(output_dir, "worker_stderr.txt"), worker_stderr
    )

    integrity_ok = True
    integrity_differences = []
    state_after = None
    hashes_after = None
    try:
        state_after = git_state(project_root)
        validate_git_state(state_after)
    except Exception as error:
        integrity_ok = False
        integrity_differences.append("Git after-check: {}".format(error))
    if state_after is not None:
        write_text_exclusive(
            safe_output_path(output_dir, "git_status_after.txt"),
            format_git_state(state_after),
        )
    else:
        write_text_exclusive(
            safe_output_path(output_dir, "git_status_after.txt"),
            "Git after-check could not be collected.\n",
        )

    try:
        hashes_after = hash_manifest(named_paths)
        hashes_equal, differences = compare_hash_manifests(
            hashes_before, hashes_after
        )
        if not hashes_equal:
            integrity_ok = False
            integrity_differences.extend(differences)
    except Exception as error:
        hashes_after = {"collection_error": str(error)}
        integrity_ok = False
        integrity_differences.append("Hash after-check: {}".format(error))
    write_json(safe_output_path(output_dir, "input_hashes_after.json"), hashes_after)

    sibling_entries = list(full_root.iterdir())
    if len(sibling_entries) != 1 or sibling_entries[0].resolve() != output_dir:
        integrity_ok = False
        integrity_differences.append("outputs/full contains an unexpected sibling entry")

    summary = None
    completion = None
    try:
        summary_path = output_dir / "full_result_summary.json"
        completion_path = output_dir / "worker_completion.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if completion_path.is_file():
            completion = json.loads(completion_path.read_text(encoding="utf-8"))
    except Exception as error:
        launcher_error = launcher_error or "Result readback failed: {}".format(error)

    status = "success"
    if (
        worker_returncode != 0
        or launcher_error is not None
        or not isinstance(completion, dict)
        or not isinstance(summary, dict)
        or completion.get("status") != "success"
    ):
        status = "failed"
    if not integrity_ok:
        status = "invalid_integrity"
    if status == "success":
        if (
            completion.get("completed_image_count") != 39
            or completion.get("forward_count") != 39
            or completion.get("visualization_count") != 468
            or completion.get("training_count") != 0
        ):
            status = "failed"
            launcher_error = "Worker completion cardinality is invalid"

    final_output_validation = None
    if status == "success":
        try:
            required_summary_keys = {
                "summary_rows",
                "diagnostic_rows",
                "group_rows",
                "transition_counts",
                "classification_summary",
            }
            if not required_summary_keys.issubset(set(summary)):
                raise IntegrityError("Full result summary is incomplete")
            if len(summary["summary_rows"]) != 4:
                raise IntegrityError("Full result summary must contain four maps")
            final_output_validation = validate_final_outputs(output_dir, summary)
        except Exception as error:
            status = "failed"
            launcher_error = "Final output validation failed: {}".format(error)

    report_text = markdown_report(
        status,
        summary,
        test_summary,
        integrity_ok,
        integrity_differences,
        output_dir,
    )
    write_text_exclusive(report_path, report_text)
    report_sha256 = sha256_file(report_path)

    run_status = {
        "status": status,
        "worker_returncode": worker_returncode,
        "launcher_error": launcher_error,
        "integrity_ok": integrity_ok,
        "integrity_differences": integrity_differences,
        "elapsed_seconds": time.time() - start_time,
        "runtime_root": str(runtime_root.resolve()) if runtime_root else None,
        "training_count": 0,
        "expected_image_count": 39,
        "completed_image_count": completion.get("completed_image_count") if completion else 0,
        "forward_count": completion.get("forward_count") if completion else 0,
        "visualization_count": completion.get("visualization_count") if completion else 0,
        "existing_tests_passed": test_summary["existing_tests_passed"],
        "existing_test_count": test_summary["existing_test_count"],
        "full_tests_passed": test_summary["full_tests_passed"],
        "full_test_count": test_summary["full_test_count"],
        "total_tests_passed": test_summary["total_tests_passed"],
        "total_test_count": test_summary["total_test_count"],
        "result_report_path": str(report_path),
        "result_report_sha256": report_sha256,
        "final_output_validation": final_output_validation,
    }
    write_json(
        safe_output_path(output_dir, "artifact_manifest.json"),
        artifact_manifest(output_dir),
    )
    # run_status is the final state file. The artifact manifest intentionally
    # excludes run_status because it does not exist until the manifest succeeds.
    write_json(safe_output_path(output_dir, "run_status.json"), run_status)
    _FINALIZER_CONTEXT["normal_finalization_complete"] = True

    print("PILOT39_FULL_STATUS={}".format(status), flush=True)
    print("PILOT39_FULL_OUTPUT_DIR={}".format(output_dir), flush=True)
    print("PILOT39_FULL_REPORT={}".format(report_path), flush=True)
    return 0 if status == "success" else 1


if __name__ == "__main__":
    exit_code = 1
    uncaught_error = None
    try:
        exit_code = main()
    except Exception as error:
        uncaught_error = "{}: {}".format(type(error).__name__, error)
        traceback.print_exc()
    finally:
        emergency_finalize(_FINALIZER_CONTEXT, uncaught_error)
    sys.exit(exit_code)
