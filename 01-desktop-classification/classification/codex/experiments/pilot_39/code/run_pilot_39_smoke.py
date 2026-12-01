"""Integrity launcher for the authorized PILOT-39-SMOKE run."""

from __future__ import print_function

import json
import os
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
    directory_is_empty,
    format_git_state,
    git_state,
    hash_manifest,
    safe_output_path,
    validate_git_state,
    write_json,
)


EXPECTED_INPUT_HASHES = {
    "VIT/models/Deit.py": "92D595DD3D5B4193273A5462A481CC795D13C6E0567FD76EA4310A227E8C14DE",
    "VIT/result/p2_440_22/model_best.pth": "F82099D596DD2F74B73EB4949AAE4602B195E83A7C0E47E4D920043AECE1C4E5",
    "data/Aurora/box.txt": "35A68BA6B0D642D869A579427247672412D5C7FCEF71ABE4CA7A9A1CCAA842C4",
    "data/Aurora/loc_test/N20031228G060010.jpg": "ABEA25EBB16A09E220612CE1A3D6FC0F90733069991BD5EE30A618C49B00A48B",
    "data/Aurora/loc_test/N20080111G052920.jpg": "0FD337E43E83E5AE9267670091C9D2FAED221BCAFDA90AD6E2591B76DD184B09",
    "data/Aurora/loc_test/N20060303G040750.jpg": "DCDB7A7D8311916E5ACB38A5BA1D359D8DEF98F86A20A1C416378146E35EC15B",
}


def required_paths(project_root, pilot_root):
    named = []
    for relative in EXPECTED_INPUT_HASHES:
        named.append((relative, project_root / Path(relative)))
    for root_name, root in (
        ("experiment_code", pilot_root / "code"),
        ("experiment_tests", pilot_root / "tests"),
        ("experiment_reports", pilot_root / "reports"),
    ):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                logical = "{}::{}".format(root_name, path.relative_to(root).as_posix())
                named.append((logical, path))
    return named


def validate_expected_hashes(manifest):
    differences = []
    for logical_name, expected in EXPECTED_INPUT_HASHES.items():
        actual = manifest.get(logical_name, {}).get("sha256")
        if actual != expected:
            differences.append(
                "{} expected {} but got {}".format(logical_name, expected, actual)
            )
    if differences:
        raise IntegrityError("Input hash preflight failed: " + "; ".join(differences))


def configure_worker_environment(pilot_root, timestamp):
    runtime_temp = pilot_root / "temporary" / ("runtime_" + timestamp)
    runtime_temp.mkdir(parents=True, exist_ok=False)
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
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    created_cache_paths = set()
    for variable, directory_name in cache_names.items():
        path = runtime_temp / directory_name
        if path not in created_cache_paths:
            path.mkdir(parents=True, exist_ok=False)
            created_cache_paths.add(path)
        environment[variable] = str(path)
    environment["PILOT39_RUNTIME_TEMP"] = str(runtime_temp)
    return environment, runtime_temp


def write_text(path, text):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def main():
    pilot_root = CODE_DIR.parent
    project_root = pilot_root.parents[2]
    smoke_root = pilot_root / "outputs" / "smoke"
    full_root = pilot_root / "outputs" / "full"

    if not directory_is_empty(full_root):
        raise IntegrityError("outputs/full must exist and be empty")

    state_before = git_state(project_root)
    validate_git_state(state_before)
    named_paths = required_paths(project_root, pilot_root)
    hashes_before = hash_manifest(named_paths)
    validate_expected_hashes(hashes_before)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = smoke_root / timestamp
    output_dir.mkdir(parents=False, exist_ok=False)
    print("PILOT39_OUTPUT_DIR={}".format(output_dir.resolve()), flush=True)

    write_text(
        safe_output_path(output_dir, "git_status_before.txt"),
        format_git_state(state_before),
    )
    write_json(
        safe_output_path(output_dir, "input_hashes_before.json"), hashes_before
    )

    worker_path = CODE_DIR / "smoke_worker.py"
    worker_command = [
        sys.executable,
        "-B",
        str(worker_path),
        "--output-dir",
        str(output_dir.resolve()),
        "--device",
        "auto",
    ]
    run_config = {
        "experiment": "PILOT-39-SMOKE",
        "timestamp": timestamp,
        "project_root": str(project_root.resolve()),
        "pilot_root": str(pilot_root.resolve()),
        "output_dir": str(output_dir.resolve()),
        "images": [
            {"filename": "N20031228G060010.jpg", "gt_count": 1},
            {"filename": "N20080111G052920.jpg", "gt_count": 2},
            {"filename": "N20060303G040750.jpg", "gt_count": 3},
        ],
        "image_count": 3,
        "training_count": 0,
        "checkpoint": "VIT/result/p2_440_22/model_best.pth",
        "checkpoint_load": "strict=True; no key rewrite and no fallback",
        "maps": ["M0_SAF_only", "M1_SA_x_SAF", "M2_PSA_only", "M3_PSA_x_SAF"],
        "protocol": {
            "minmax_stage": "separately after each final 440x440 map is formed",
            "threshold_type": "absolute",
            "threshold": 0.2,
            "threshold_comparison": ">=",
            "connected_components": "8-connectivity, all area>=1",
            "iou": "continuous coordinates, no +1, match iff >0.5",
            "matching_objective": "max match count; max total IoU; deterministic prediction-coordinate/GT-order tie-break",
        },
        "worker_command": worker_command,
    }
    write_json(safe_output_path(output_dir, "run_config.json"), run_config)

    worker_returncode = None
    worker_stdout = ""
    worker_stderr = ""
    launcher_error = None
    start_time = time.time()
    environment = None
    runtime_temp = None

    try:
        environment, runtime_temp = configure_worker_environment(pilot_root, timestamp)
        process = subprocess.run(
            worker_command,
            cwd=str(pilot_root),
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        worker_returncode = process.returncode
        worker_stdout = process.stdout.decode("utf-8", errors="replace")
        worker_stderr = process.stderr.decode("utf-8", errors="replace")
        write_text(safe_output_path(output_dir, "worker_stdout.txt"), worker_stdout)
        write_text(safe_output_path(output_dir, "worker_stderr.txt"), worker_stderr)
        if worker_returncode != 0:
            raise RuntimeError("Worker exited with code {}".format(worker_returncode))
    except Exception as error:
        launcher_error = "{}: {}".format(type(error).__name__, error)
        if not worker_stderr:
            worker_stderr = traceback.format_exc()
            write_text(safe_output_path(output_dir, "worker_stderr.txt"), worker_stderr)
        if not (output_dir / "worker_stdout.txt").exists():
            write_text(safe_output_path(output_dir, "worker_stdout.txt"), worker_stdout)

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
        write_text(
            safe_output_path(output_dir, "git_status_after.txt"),
            format_git_state(state_after),
        )
    else:
        write_text(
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
    write_json(
        safe_output_path(output_dir, "input_hashes_after.json"), hashes_after
    )

    if not directory_is_empty(full_root):
        integrity_ok = False
        integrity_differences.append("outputs/full is no longer empty")

    status = "success"
    if launcher_error is not None or worker_returncode != 0:
        status = "failed"
    if not integrity_ok:
        status = "invalid_integrity"
    run_status = {
        "status": status,
        "worker_returncode": worker_returncode,
        "launcher_error": launcher_error,
        "integrity_ok": integrity_ok,
        "integrity_differences": integrity_differences,
        "elapsed_seconds": time.time() - start_time,
        "runtime_temp": str(runtime_temp.resolve()) if runtime_temp else None,
        "training_count": 0,
        "authorized_image_count": 3,
    }
    write_json(safe_output_path(output_dir, "run_status.json"), run_status)
    manifest = artifact_manifest(output_dir)
    write_json(safe_output_path(output_dir, "artifact_manifest.json"), manifest)

    print("PILOT39_STATUS={}".format(status), flush=True)
    print("PILOT39_OUTPUT_DIR={}".format(output_dir.resolve()), flush=True)
    if status != "success":
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
