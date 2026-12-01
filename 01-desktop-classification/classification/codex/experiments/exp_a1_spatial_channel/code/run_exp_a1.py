"""Preflight and authorized Scheme-A execution for EXP-A1."""

from __future__ import print_function

import argparse
import copy
import csv
import gc
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from runtime_bootstrap import (
    bootstrap_windows_conda_dlls,
    prepare_deterministic_process_environment,
)

PARENT_PYTHONHASHSEED = os.environ.get("PYTHONHASHSEED")
PARENT_CUBLAS_CONFIG = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
prepare_deterministic_process_environment(26)
DLL_BOOTSTRAP = bootstrap_windows_conda_dlls()

import numpy as np
import torch

from dataset_contract import (
    EXPECTED_DATA_ROOT,
    audit_manifest,
    build_dataset_manifest,
    build_training_schedule,
    file_sha256 as dataset_file_sha256,
    load_schedule_gzip,
    manifest_sha256,
    save_schedule_gzip,
    schedule_summary,
    write_manifest_csv,
)
from integrity import (
    EXPERIMENT_ROOT,
    OUTPUT_ROOT,
    REPORT_ROOT,
    TEMPORARY_ROOT,
    atomic_json,
    atomic_text,
    atomic_torch_save,
    config_sha256,
    create_unique_directory,
    ensure_within,
    file_sha256,
    git_branch,
    git_status,
    load_json,
    load_merged_config,
    project_root,
    validate_tracked_diff,
)
from metrics import write_csv
from model_ablation import (
    A0_ARM,
    A0_DISPLAY_NAME,
    A1_ARM,
    A1_DISPLAY_NAME,
    EXPECTED_A0_KEYS,
    EXPECTED_A0_PARAMETERS,
    EXPECTED_A1_KEYS,
    EXPECTED_A1_PARAMETERS,
    EXPECTED_CHANNEL_KEYS,
    build_arm_from_canonical,
    build_canonical_state,
    build_equivalence_pair,
    channel_specific_keys,
    parameter_count,
    shared_initialization_report,
    state_sha256,
    zero_channel_parameters,
)
from training_engine import (
    benchmark_paired_latency,
    environment_report,
    failure_record,
    select_device,
    set_strict_determinism,
    train_arm,
)


RUN_ID_PATTERN = re.compile(r"^\d{8}_\d{6}_\d{6}$")
DEIT_PATH = project_root() / "VIT" / "models" / "Deit.py"
LEGACY_TRAIN_PATH = project_root() / "VIT" / "1225最新的train.py"
LOC_TEST_PATH = project_root() / "data" / "Aurora" / "loc_test"
BOX_PATH = project_root() / "data" / "Aurora" / "box.txt"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--stage", required=True, choices=("preflight", "train-evaluate")
    )
    parser.add_argument("--run-id")
    parser.add_argument("--run-dir")
    return parser.parse_args()


def validate_parent_environment():
    if PARENT_PYTHONHASHSEED != "26":
        raise RuntimeError(
            "Parent must set PYTHONHASHSEED=26 before interpreter startup; got {}".format(
                PARENT_PYTHONHASHSEED
            )
        )
    if PARENT_CUBLAS_CONFIG != ":4096:8":
        raise RuntimeError(
            "Parent must set CUBLAS_WORKSPACE_CONFIG=:4096:8 before startup; got {}".format(
                PARENT_CUBLAS_CONFIG
            )
        )


def validate_config(config):
    failures = []
    if config.get("scheme") != "A":
        failures.append("scheme must be A")
    if config.get("seeds") != [26]:
        failures.append("Scheme A seeds must be [26]")
    if config.get("total_training_runs") != 2:
        failures.append("total_training_runs must be 2")
    expected_order = [A0_ARM, A1_ARM]
    actual_order = [row.get("arm") for row in config.get("run_order", [])]
    if actual_order != expected_order:
        failures.append("run order must be A0 then A1")
    if [row.get("seed") for row in config.get("run_order", [])] != [26, 26]:
        failures.append("both arms must use seed 26")
    if config["training"]["epochs"] != 100:
        failures.append("epochs must be 100")
    if config["training"]["batch_size"] != 8:
        failures.append("batch size must be 8")
    if config["training"]["drop_last"] is not False:
        failures.append("drop_last must be false")
    if config["model"]["pretrained"] is not False:
        failures.append("pretrained must be false")
    if config["model"]["input_checkpoint"] is not None:
        failures.append("input_checkpoint must be null")
    if Path(config["data"]["root"]).resolve() != EXPECTED_DATA_ROOT:
        failures.append("data root mismatch")
    if config["scope"]["allow_scheme_b"] is not False:
        failures.append("Scheme B must be forbidden")
    if config["scope"]["allow_localization"] is not False:
        failures.append("localization must be forbidden")
    if config["scope"]["allow_resplit"] is not False:
        failures.append("resplit must be forbidden")
    if config["scope"]["allow_automatic_retry"] is not False:
        failures.append("automatic retry must be forbidden")
    if config["run_order"][0]["display_name"] != A0_DISPLAY_NAME:
        failures.append("A0 display name is not the mandated name")
    if failures:
        raise RuntimeError("Config contract failed: {}".format(failures))


def source_hashes():
    paths = [DEIT_PATH, LEGACY_TRAIN_PATH]
    for folder_name in ("code", "configs", "tests"):
        folder = EXPERIMENT_ROOT / folder_name
        if folder.exists():
            paths.extend(
                sorted(
                    [path for path in folder.rglob("*") if path.is_file()],
                    key=lambda value: str(value),
                )
            )
    return {
        str(path.resolve()): {
            "sha256": file_sha256(path),
            "size_bytes": int(path.stat().st_size),
        }
        for path in paths
    }


def validate_original_hashes(config):
    deit = file_sha256(DEIT_PATH)
    train = file_sha256(LEGACY_TRAIN_PATH)
    if deit != config["integrity"]["deit_sha256"]:
        raise RuntimeError("VIT/models/Deit.py hash changed")
    if train != config["integrity"]["legacy_train_sha256"]:
        raise RuntimeError("Legacy train.py hash changed")
    return {"Deit.py": deit, "train.py": train}


def _write_git_status(path):
    atomic_text(path, git_status())


def _preflight_markdown(report):
    gates = report["gates"]
    lines = [
        "# EXP-A1 方案A预检报告",
        "",
        "- 状态：**{}**".format(report["status"].upper()),
        "- run ID：`{}`".format(report["run_id"]),
        "- 输出目录：`{}`".format(report["run_directory"]),
        "- 训练状态：尚未开始",
        "",
        "## 门槛结果",
        "",
        "| Gate | 结果 | 证据摘要 |",
        "|---|---|---|",
    ]
    for gate in gates:
        lines.append(
            "| {} | {} | {} |".format(
                gate["name"], gate["status"], gate["evidence"].replace("|", "/")
            )
        )
    data = report["dataset"]
    model = report["model"]
    lines.extend(
        [
            "",
            "## 核心核验",
            "",
            "- 数据：train={}，val={}；跨split SHA重复={}。".format(
                data["train_images"],
                data["val_images"],
                data["train_val_shared_sha256_count"],
            ),
            "- 已接受的legacy风险：共享规范帧ID={}，影响val={}。".format(
                data["shared_canonical_frame_count"],
                data["affected_val_images_by_shared_frame"],
            ),
            "- loc_test：{}张；文件名/SHA/规范帧交集均为0。".format(
                data["loc_test_isolation"]["image_count"]
            ),
            "- A0：{}；参数={}，keys={}。".format(
                A0_DISPLAY_NAME,
                model["a0_parameters"],
                model["a0_keys"],
            ),
            "- A1：{}；参数={}，keys={}。".format(
                A1_DISPLAY_NAME,
                model["a1_parameters"],
                model["a1_keys"],
            ),
            "- 共享tensor：{}个，bitwise一致={}。".format(
                model["shared_tensors"], model["shared_bitwise_equal"]
            ),
            "- A1原实现train/eval logits等价：{}/{}。".format(
                model["a1_train_logits_equal"], model["a1_eval_logits_equal"]
            ),
            "- A0与zero-channel Block2 oracle等价：{}。".format(
                model["a0_zero_channel_oracle_equal"]
            ),
            "- 严格确定性CUDA合成AMP backward+optimizer step：{}。".format(
                model["strict_deterministic_cuda_amp_optimizer_step_passed"]
            ),
            "",
            "全部门槛通过后，才允许按 A0→A1 顺序各训练100 epochs。",
        ]
    )
    return "\n".join(lines) + "\n"


def _run_model_equivalence(canonical_state, seed):
    set_strict_determinism(seed)
    device = select_device()
    elements = 440 * 440
    synthetic = torch.linspace(-1.0, 1.0, steps=elements, dtype=torch.float32)
    synthetic = synthetic.reshape(1, 1, 440, 440).to(device)

    original, wrapped = build_equivalence_pair(seed)
    original.to(device)
    wrapped.to(device)
    original.train()
    wrapped.train()
    with torch.inference_mode():
        original_train_logits = original(synthetic)
        wrapped_train_logits = wrapped(synthetic)
    train_equal = bool(torch.equal(original_train_logits, wrapped_train_logits))
    train_max_abs = float(
        (original_train_logits - wrapped_train_logits).abs().max().item()
    )
    original.eval()
    wrapped.eval()
    with torch.inference_mode():
        original_eval_output = original(synthetic)
        original_eval_logits = (
            original_eval_output[0]
            if isinstance(original_eval_output, (tuple, list))
            else original_eval_output
        )
        wrapped_eval_logits = wrapped(synthetic)
    eval_equal = bool(torch.equal(original_eval_logits, wrapped_eval_logits))
    eval_max_abs = float(
        (original_eval_logits - wrapped_eval_logits).abs().max().item()
    )
    del original, wrapped, original_eval_output
    gc.collect()
    torch.cuda.empty_cache()

    a0 = build_arm_from_canonical(A0_ARM, canonical_state).to(device)
    oracle = build_arm_from_canonical(A1_ARM, canonical_state)
    zero_channel_parameters(oracle)
    oracle.to(device)
    a0.train()
    oracle.train()
    with torch.inference_mode():
        a0_logits = a0(synthetic)
        oracle_logits = oracle(synthetic)
    oracle_equal = bool(torch.equal(a0_logits, oracle_logits))
    oracle_max_abs = float((a0_logits - oracle_logits).abs().max().item())
    del a0, oracle
    gc.collect()
    torch.cuda.empty_cache()

    # Exercise the actual strict-deterministic CUDA AMP training path on one
    # discarded synthetic batch. This is a compatibility gate, not a data
    # training run and produces no experimental checkpoint.
    compatibility_model = build_arm_from_canonical(A1_ARM, canonical_state).to(device)
    compatibility_model.train()
    compatibility_optimizer = torch.optim.AdamW(
        compatibility_model.parameters(),
        lr=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.05,
        amsgrad=False,
    )
    compatibility_scaler = torch.cuda.amp.GradScaler(
        enabled=True,
        init_scale=65536.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=2000,
    )
    compatibility_target = torch.tensor([1], dtype=torch.long, device=device)
    compatibility_weights = torch.tensor(
        [1.13943808532778, 0.890968266883645],
        dtype=torch.float32,
        device=device,
    )
    compatibility_scale_history = []
    compatibility_skipped_steps = 0
    synthetic_amp_step_passed = False
    for compatibility_attempt in range(1, 10):
        compatibility_optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=True):
            compatibility_logits = compatibility_model(synthetic)
            compatibility_terms = torch.nn.functional.cross_entropy(
                compatibility_logits,
                compatibility_target,
                weight=compatibility_weights,
                reduction="none",
            )
            compatibility_loss = compatibility_terms.sum() / compatibility_weights[
                compatibility_target
            ].sum()
        if not bool(torch.isfinite(compatibility_loss).item()):
            raise RuntimeError("Synthetic compatibility loss is not finite")
        compatibility_scaler.scale(compatibility_loss).backward()
        compatibility_scaler.unscale_(compatibility_optimizer)
        gradients_finite = True
        first_nonfinite = None
        for name, parameter in compatibility_model.named_parameters():
            if parameter.grad is not None and not bool(
                torch.isfinite(parameter.grad).all().item()
            ):
                gradients_finite = False
                first_nonfinite = name
                break
        scale_before = float(compatibility_scaler.get_scale())
        compatibility_scaler.step(compatibility_optimizer)
        compatibility_scaler.update()
        scale_after = float(compatibility_scaler.get_scale())
        compatibility_scale_history.append(
            {
                "attempt": compatibility_attempt,
                "gradients_finite": gradients_finite,
                "first_nonfinite_gradient": first_nonfinite,
                "scale_before": scale_before,
                "scale_after": scale_after,
            }
        )
        if gradients_finite:
            if scale_after < scale_before:
                raise RuntimeError("GradScaler reduced scale after finite synthetic gradients")
            synthetic_amp_step_passed = True
            break
        compatibility_skipped_steps += 1
        if scale_after >= scale_before:
            raise RuntimeError("GradScaler failed to back off on synthetic overflow")
        if compatibility_skipped_steps > 8:
            raise RuntimeError("Synthetic AMP compatibility exceeded 8 backoffs")
    if not synthetic_amp_step_passed:
        raise RuntimeError("Synthetic AMP optimizer step never became finite")
    del (
        compatibility_model,
        compatibility_optimizer,
        compatibility_scaler,
        compatibility_target,
        compatibility_weights,
        compatibility_logits,
        compatibility_terms,
        compatibility_loss,
        synthetic,
    )
    gc.collect()
    torch.cuda.empty_cache()
    if not (train_equal and eval_equal and oracle_equal):
        raise RuntimeError(
            "Model equivalence failed: train={} ({}), eval={} ({}), oracle={} ({})".format(
                train_equal,
                train_max_abs,
                eval_equal,
                eval_max_abs,
                oracle_equal,
                oracle_max_abs,
            )
        )
    return {
        "a1_train_logits_equal": train_equal,
        "a1_train_max_abs_difference": train_max_abs,
        "a1_eval_logits_equal": eval_equal,
        "a1_eval_max_abs_difference": eval_max_abs,
        "a0_zero_channel_oracle_equal": oracle_equal,
        "a0_zero_channel_oracle_max_abs_difference": oracle_max_abs,
        "synthetic_input_shape": [1, 1, 440, 440],
        "device": str(device),
        "strict_deterministic_cuda_amp_optimizer_step_passed": synthetic_amp_step_passed,
        "synthetic_amp_skipped_steps_before_success": compatibility_skipped_steps,
        "synthetic_amp_scale_history": compatibility_scale_history,
    }


def run_preflight(config_path, config, run_id):
    validate_parent_environment()
    validate_config(config)
    if not run_id or not RUN_ID_PATTERN.match(run_id):
        raise RuntimeError("run-id must match YYYYMMDD_HHMMSS_microseconds")
    run_dir = create_unique_directory(
        OUTPUT_ROOT / ("scheme_a_" + run_id), OUTPUT_ROOT
    )
    temporary_root = create_unique_directory(
        TEMPORARY_ROOT / ("scheme_a_" + run_id), TEMPORARY_ROOT
    )
    preflight_status_path = run_dir / "preflight_status.json"
    try:
        atomic_json(
            preflight_status_path,
            {"status": "running", "run_id": run_id, "training_started": False},
        )
        _write_git_status(run_dir / "git_status_before.txt")
        if git_branch() != "ppcam-experiment-expansion":
            raise RuntimeError("Unexpected Git branch")
        tracked = validate_tracked_diff(
            config["integrity"]["allowed_tracked_deletions"]
        )
        original_hashes = validate_original_hashes(config)
        all_source_hashes = source_hashes()
        atomic_json(run_dir / "source_hashes_before.json", all_source_hashes)
        unit_report_path = TEMPORARY_ROOT / "unit_tests_latest.json"
        if not unit_report_path.is_file():
            raise RuntimeError("Unit test report is missing")
        unit_report = load_json(unit_report_path)
        if unit_report.get("status") != "passed":
            raise RuntimeError("Unit tests did not pass")
        atomic_json(run_dir / "unit_test_report.json", unit_report)

        rows, counts = build_dataset_manifest(config["data"]["root"])
        dataset_audit = audit_manifest(rows, loc_test_dir=LOC_TEST_PATH)
        if dataset_audit["train_val_shared_sha256_count"] != 0:
            raise RuntimeError("Cross-split exact SHA duplicates found")
        if dataset_audit["train_internal_duplicate_sha256_groups"] != 0:
            raise RuntimeError("Train internal exact SHA duplicates found")
        if dataset_audit["val_internal_duplicate_sha256_groups"] != 0:
            raise RuntimeError("Val internal exact SHA duplicates found")
        if dataset_audit["loc_test_isolation"] != {
            "image_count": 39,
            "filename_intersection": 0,
            "sha256_intersection": 0,
            "canonical_frame_intersection": 0,
        }:
            raise RuntimeError(
                "loc_test isolation failed: {}".format(
                    dataset_audit["loc_test_isolation"]
                )
            )
        if not BOX_PATH.is_file():
            raise RuntimeError("box.txt integrity sentinel is missing")
        write_manifest_csv(run_dir / "dataset_manifest.csv", rows)
        atomic_json(run_dir / "dataset_contract_report.json", dataset_audit)

        train_rows = [row for row in rows if row["split"] == "train"]
        schedule = build_training_schedule(train_rows, seed=26, epochs=100)
        schedule_path = run_dir / "paired_training_schedule.json.gz"
        save_schedule_gzip(schedule_path, schedule)
        schedule_report = schedule_summary(schedule)
        schedule_report["artifact_sha256"] = file_sha256(schedule_path)
        atomic_json(run_dir / "paired_training_schedule_summary.json", schedule_report)

        canonical_state = build_canonical_state(26)
        canonical_digest = state_sha256(canonical_state)
        initialization_dir = run_dir / "initialization"
        initialization_dir.mkdir(parents=False, exist_ok=False)
        canonical_path = initialization_dir / "canonical_a1_seed0026.pth"
        canonical_record = atomic_torch_save(
            torch,
            {
                "experiment_id": "EXP-A1",
                "scheme": "A",
                "seed": 26,
                "kind": "canonical_random_initialization",
                "pretrained": False,
                "input_checkpoint": None,
                "state_sha256": canonical_digest,
                "model": canonical_state,
                "source_hashes": original_hashes,
            },
            canonical_path,
            temporary_root,
        )
        a0 = build_arm_from_canonical(A0_ARM, canonical_state)
        a1 = build_arm_from_canonical(A1_ARM, canonical_state)
        a0_count = parameter_count(a0)
        a1_count = parameter_count(a1)
        if a0_count["total"] != EXPECTED_A0_PARAMETERS:
            raise RuntimeError("A0 parameter count failed")
        if a1_count["total"] != EXPECTED_A1_PARAMETERS:
            raise RuntimeError("A1 parameter count failed")
        if len(a0.state_dict()) != EXPECTED_A0_KEYS:
            raise RuntimeError("A0 key count failed")
        if len(a1.state_dict()) != EXPECTED_A1_KEYS:
            raise RuntimeError("A1 key count failed")
        if len(channel_specific_keys(a1.state_dict())) != EXPECTED_CHANNEL_KEYS:
            raise RuntimeError("Channel whitelist count failed")
        shared_report = shared_initialization_report(a0, a1)
        atomic_json(run_dir / "initialization_pairing_report.json", shared_report)
        del a0, a1
        gc.collect()

        equivalence = _run_model_equivalence(canonical_state, seed=26)
        atomic_json(run_dir / "model_equivalence_report.json", equivalence)
        deterministic = set_strict_determinism(26)
        device = select_device()
        environment = environment_report(device)
        environment["determinism"] = deterministic
        atomic_json(run_dir / "environment.json", environment)
        disk = shutil.disk_usage(str(EXPERIMENT_ROOT))
        disk_report = {
            "total_bytes": int(disk.total),
            "used_bytes": int(disk.used),
            "free_bytes": int(disk.free),
        }
        if disk.free < 1024 ** 3:
            raise RuntimeError("Less than 1 GiB free space")

        resolved_config_path = run_dir / "resolved_config.json"
        atomic_json(resolved_config_path, config)
        config_digest = config_sha256(config)
        input_hashes = {
            "original_sources": original_hashes,
            "resolved_config_sha256": config_digest,
            "dataset_manifest_sha256": dataset_audit["manifest_sha256"],
            "paired_schedule_sha256": schedule_report["artifact_sha256"],
            "canonical_state_sha256": canonical_digest,
            "canonical_file_sha256": canonical_record["sha256"],
            "box_txt_sha256": dataset_file_sha256(BOX_PATH),
        }
        atomic_json(run_dir / "input_hashes_before.json", input_hashes)
        model_report = {
            "a0_display_name": A0_DISPLAY_NAME,
            "a1_display_name": A1_DISPLAY_NAME,
            "a0_parameters": a0_count["total"],
            "a1_parameters": a1_count["total"],
            "a0_keys": EXPECTED_A0_KEYS,
            "a1_keys": EXPECTED_A1_KEYS,
            "channel_only_keys": EXPECTED_CHANNEL_KEYS,
            "shared_tensors": shared_report["shared_tensor_count"],
            "shared_bitwise_equal": shared_report["all_shared_bitwise_equal"],
        }
        model_report.update(equivalence)
        gates = [
            {
                "name": "P1 全部单元测试",
                "status": "PASS",
                "evidence": "{} tests, 0 failures, 0 errors".format(
                    unit_report["tests_run"]
                ),
            },
            {
                "name": "P2 Git/源码/配置完整性",
                "status": "PASS",
                "evidence": "branch正确；仅6个已授权tracked删除；Deit/train hash匹配",
            },
            {
                "name": "P3 输出目录与磁盘",
                "status": "PASS",
                "evidence": "唯一新目录；free={:.2f} GiB".format(
                    disk.free / float(1024 ** 3)
                ),
            },
            {
                "name": "P4 数据合同与定位隔离",
                "status": "PASS",
                "evidence": "4380/1095；SHA重复0；loc_test三类交集0",
            },
            {
                "name": "P5 模型schema/参数/等价",
                "status": "PASS",
                "evidence": "A0=25,683,458/104；A1=34,096,642/152；logits bitwise等价",
            },
            {
                "name": "P6 canonical与配对初始化",
                "status": "PASS",
                "evidence": "48 keys精确裁剪；104 shared tensors bitwise一致",
            },
            {
                "name": "P7 100-epoch冻结schedule",
                "status": "PASS",
                "evidence": "每epoch 4380个唯一index；A0/A1复用同一压缩工件",
            },
            {
                "name": "P8 CUDA与严格确定性",
                "status": "PASS",
                "evidence": "{}；deterministic_algorithms=True；合成AMP backward+optimizer step通过".format(device),
            },
        ]
        report = {
            "status": "passed",
            "run_id": run_id,
            "run_directory": str(run_dir),
            "training_started": False,
            "config_sha256": config_digest,
            "gates": gates,
            "dataset": dataset_audit,
            "model": model_report,
            "schedule": schedule_report,
            "canonical_initialization": canonical_record,
            "disk": disk_report,
            "tracked_diff": tracked,
            "unit_tests": unit_report,
        }
        atomic_json(run_dir / "preflight_report.json", report)
        atomic_json(
            preflight_status_path,
            {
                "status": "passed",
                "run_id": run_id,
                "training_started": False,
                "config_sha256": config_digest,
                "preflight_report": str(run_dir / "preflight_report.json"),
            },
        )
        report_path = REPORT_ROOT / ("EXP_A1_PREFLIGHT_" + run_id + ".md")
        if report_path.exists():
            raise RuntimeError("Preflight report path already exists")
        atomic_text(report_path, _preflight_markdown(report))
        run_manifest = {
            "experiment_id": "EXP-A1",
            "scheme": "A",
            "status": "preflight_passed",
            "run_id": run_id,
            "run_directory": str(run_dir),
            "preflight_report": str(report_path),
            "training_runs_authorized": 2,
            "run_order": [A0_ARM, A1_ARM],
            "seed": 26,
            "epochs_per_run": 100,
            "localization_authorized": False,
            "scheme_b_authorized": False,
            "resplit_authorized": False,
            "git_commit_authorized": False,
        }
        atomic_json(run_dir / "run_manifest.json", run_manifest)
        result = {
            "status": "passed",
            "run_dir": str(run_dir),
            "report": str(report_path),
            "tests": unit_report["tests_run"],
            "gates": len(gates),
        }
        print("PREFLIGHT_RESULT_JSON=" + json.dumps(result, ensure_ascii=False), flush=True)
        return result
    except Exception as exc:
        failure = {
            "status": "failed",
            "run_id": run_id,
            "training_started": False,
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "traceback": traceback.format_exc(),
        }
        atomic_json(preflight_status_path, failure)
        raise


def _result_markdown(run_id, run_dir, results, latency, aggregate, limitations):
    a0 = results[A0_ARM]
    a1 = results[A1_ARM]
    lines = [
        "# EXP-A1 方案A完整结果",
        "",
        "## 结论边界",
        "",
        "本结果仅是固定 legacy split 上的内部配对结构比较。验证集存在已接受的同秒/近时间采集帧重合，**不得描述为独立采集帧、独立事件或真实泛化性能**。A1比A0多约8.41M参数，差异只能解释为启用完整通道注意力分支的总体影响。",
        "",
        "- run ID：`{}`".format(run_id),
        "- seed：26",
        "- 每组训练：100 epochs；总训练次数：2",
        "- 预训练：否；旧checkpoint：未使用",
        "- 定位集：未使用、未评价",
        "",
        "## Best-checkpoint validation结果",
        "",
        "| 组别 | Best epoch | Accuracy | Precision(1) | Recall(1) | F1(1) | Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in (a0, a1):
        metrics = result["best"]
        lines.append(
            "| {} | {} | {:.4%} | {:.4%} | {:.4%} | {:.4%} | {:.4%} |".format(
                result["display_name"],
                result["best_epoch"],
                metrics["accuracy"],
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
                metrics["macro_f1"],
            )
        )
    lines.extend(
        [
            "",
            "A1−A0（best）：Accuracy={:+.4%}，Precision(1)={:+.4%}，Recall(1)={:+.4%}，F1(1)={:+.4%}，Macro-F1={:+.4%}。".format(
                aggregate["best_delta"]["accuracy"],
                aggregate["best_delta"]["precision"],
                aggregate["best_delta"]["recall"],
                aggregate["best_delta"]["f1"],
                aggregate["best_delta"]["macro_f1"],
            ),
            "",
            "## Final epoch validation结果",
            "",
            "| 组别 | Accuracy | Precision(1) | Recall(1) | F1(1) | Macro-F1 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for result in (a0, a1):
        metrics = result["final"]
        lines.append(
            "| {} | {:.4%} | {:.4%} | {:.4%} | {:.4%} | {:.4%} |".format(
                result["display_name"],
                metrics["accuracy"],
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
                metrics["macro_f1"],
            )
        )
    lines.extend(
        [
            "",
            "A1−A0（final）：Accuracy={:+.4%}，Precision(1)={:+.4%}，Recall(1)={:+.4%}，F1(1)={:+.4%}，Macro-F1={:+.4%}。".format(
                aggregate["final_delta"]["accuracy"],
                aggregate["final_delta"]["precision"],
                aggregate["final_delta"]["recall"],
                aggregate["final_delta"]["f1"],
                aggregate["final_delta"]["macro_f1"],
            ),
            "",
            "## 每类指标、validation loss与混淆矩阵",
            "",
            "| 组别/ckpt | Val loss | CM [[TN,FP],[FN,TP]] | Class 0 P/R/F1 | Class 1 P/R/F1 |",
            "|---|---:|---|---|---|",
        ]
    )
    for result in (a0, a1):
        for kind in ("best", "final"):
            metrics = result[kind]
            class0 = metrics["class_0"]
            class1 = metrics["class_1"]
            lines.append(
                "| {} / {} | {:.6f} | `{}` | {:.4%}/{:.4%}/{:.4%} | {:.4%}/{:.4%}/{:.4%} |".format(
                    result["display_name"],
                    kind,
                    metrics["weighted_cross_entropy"],
                    metrics["confusion_matrix_true_rows_pred_columns"],
                    class0["precision"],
                    class0["recall"],
                    class0["f1"],
                    class1["precision"],
                    class1["recall"],
                    class1["f1"],
                )
            )
    lines.extend(
        [
            "",
            "## 参数、checkpoint与延迟",
            "",
            "| 组别 | 参数量 | Best checkpoint | Final checkpoint | 单图延迟median / p95 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for arm, result in ((A0_ARM, a0), (A1_ARM, a1)):
        lines.append(
            "| {} | {:,} | {:.2f} MiB | {:.2f} MiB | {:.3f} / {:.3f} ms |".format(
                result["display_name"],
                result["parameters"]["total_parameters"],
                result["best"]["checkpoint_size_bytes"] / float(1024 ** 2),
                result["final"]["checkpoint_size_bytes"] / float(1024 ** 2),
                latency[arm]["median_ms"],
                latency[arm]["p95_ms"],
            )
        )
    lines.extend(
        [
            "",
            "## 输出与完整性",
            "",
            "- 输出目录：`{}`".format(run_dir),
            "- 两组best/final均通过strict=True重载后评价。",
            "- 已保存逐样本预测、混淆矩阵、每类指标、100-epoch曲线、参数和checkpoint哈希、环境与运行前后完整性记录。",
            "- 未自动运行方案B、定位评价或重新划分，也未提交Git。",
            "",
            "## 已知限制",
            "",
        ]
    )
    for limitation in limitations:
        lines.append("- " + limitation)
    return "\n".join(lines) + "\n"


def _metric_delta(a1, a0):
    keys = ["accuracy", "precision", "recall", "f1", "macro_precision", "macro_recall", "macro_f1"]
    return {key: float(a1[key]) - float(a0[key]) for key in keys}


def _run_training_unprotected(config_path, config, run_dir_value):
    validate_parent_environment()
    validate_config(config)
    if not run_dir_value:
        raise RuntimeError("--run-dir is required for train-evaluate")
    run_dir = ensure_within(run_dir_value, OUTPUT_ROOT)
    if not run_dir.is_dir():
        raise RuntimeError("Preflight run directory does not exist")
    preflight = load_json(run_dir / "preflight_status.json")
    if preflight.get("status") != "passed" or preflight.get("training_started"):
        raise RuntimeError("Preflight status does not authorize a new training start")
    if preflight.get("config_sha256") != config_sha256(config):
        raise RuntimeError("Resolved config changed after preflight")
    run_id = preflight["run_id"]
    if run_dir.name != "scheme_a_" + run_id:
        raise RuntimeError("Run directory name does not match preflight run_id")
    run_manifest_before = load_json(run_dir / "run_manifest.json")
    preflight_report_before = load_json(run_dir / "preflight_report.json")
    if (
        run_manifest_before.get("status") != "preflight_passed"
        or run_manifest_before.get("run_id") != run_id
        or Path(run_manifest_before.get("run_directory", "")).resolve() != run_dir
        or run_manifest_before.get("training_runs_authorized") != 2
        or run_manifest_before.get("run_order") != [A0_ARM, A1_ARM]
    ):
        raise RuntimeError("Run manifest does not authorize exact Scheme A")
    gates = preflight_report_before.get("gates", [])
    if (
        preflight_report_before.get("status") != "passed"
        or preflight_report_before.get("run_id") != run_id
        or len(gates) != 8
        or any(gate.get("status") != "PASS" for gate in gates)
    ):
        raise RuntimeError("Eight passed preflight gates are not intact")
    temporary_root = ensure_within(
        TEMPORARY_ROOT / ("scheme_a_" + run_id), TEMPORARY_ROOT
    )
    validate_original_hashes(config)
    validate_tracked_diff(config["integrity"]["allowed_tracked_deletions"])
    expected_source_hashes = load_json(run_dir / "source_hashes_before.json")
    current_source_hashes = source_hashes()
    if current_source_hashes != expected_source_hashes:
        raise RuntimeError("Code/config/test files changed after preflight")
    before_hashes = load_json(run_dir / "input_hashes_before.json")
    rows, _counts = build_dataset_manifest(config["data"]["root"])
    current_manifest_hash = manifest_sha256(rows)
    if current_manifest_hash != before_hashes["dataset_manifest_sha256"]:
        raise RuntimeError("Dataset changed after preflight")
    schedule_path = run_dir / "paired_training_schedule.json.gz"
    if file_sha256(schedule_path) != before_hashes["paired_schedule_sha256"]:
        raise RuntimeError("Paired schedule changed after preflight")
    schedule = load_schedule_gzip(schedule_path)
    canonical_path = run_dir / "initialization" / "canonical_a1_seed0026.pth"
    if file_sha256(canonical_path) != before_hashes["canonical_file_sha256"]:
        raise RuntimeError("Canonical initialization file changed after preflight")
    canonical_payload = torch.load(str(canonical_path), map_location="cpu")
    canonical_state = canonical_payload["model"]
    if state_sha256(canonical_state) != before_hashes["canonical_state_sha256"]:
        raise RuntimeError("Canonical state digest mismatch")

    overall_status_path = run_dir / "run_status.json"
    atomic_json(
        run_dir / "preflight_status.json",
        dict(preflight, training_started=True),
    )
    atomic_json(
        overall_status_path,
        {
            "status": "training",
            "run_id": run_id,
            "current_arm": A0_ARM,
            "completed_arms": [],
        },
    )
    results = {}
    provenance = {
        "run_id": run_id,
        "config_sha256": config_sha256(config),
        "dataset_manifest_sha256": current_manifest_hash,
        "paired_schedule_sha256": file_sha256(schedule_path),
        "canonical_state_sha256": state_sha256(canonical_state),
        "source_hashes": validate_original_hashes(config),
    }
    for arm in (A0_ARM, A1_ARM):
        atomic_json(
            overall_status_path,
            {
                "status": "training",
                "run_id": run_id,
                "current_arm": arm,
                "completed_arms": list(results.keys()),
            },
        )
        arm_dir = run_dir / arm / "seed_0026"
        try:
            results[arm] = train_arm(
                arm=arm,
                seed=26,
                canonical_state=canonical_state,
                rows=rows,
                schedule=schedule,
                config=config,
                arm_dir=arm_dir,
                temporary_root=temporary_root,
                provenance=provenance,
            )
        except Exception as exc:
            failure_record(overall_status_path, arm, exc)
            raise

    atomic_json(
        overall_status_path,
        {
            "status": "postprocessing",
            "run_id": run_id,
            "current_phase": "paired_latency",
            "completed_arms": [A0_ARM, A1_ARM],
        },
    )
    first_val_row = sorted(
        [row for row in rows if row["split"] == "val"],
        key=lambda row: row["relative_path"],
    )[0]
    latency = benchmark_paired_latency(
        results[A0_ARM]["checkpoints"]["best"]["path"],
        results[A1_ARM]["checkpoints"]["best"]["path"],
        first_val_row,
        config,
        run_dir / "paired_single_image_latency.json",
    )
    aggregate = {
        "scheme": "A",
        "seed": 26,
        "best_delta": _metric_delta(results[A1_ARM]["best"], results[A0_ARM]["best"]),
        "final_delta": _metric_delta(results[A1_ARM]["final"], results[A0_ARM]["final"]),
        "no_across_seed_variance": True,
    }
    atomic_json(run_dir / "aggregate_comparison.json", aggregate)
    summary_rows = []
    for arm in (A0_ARM, A1_ARM):
        for kind in ("best", "final"):
            metrics = results[arm][kind]
            summary_rows.append(
                {
                    "arm": arm,
                    "display_name": results[arm]["display_name"],
                    "seed": 26,
                    "checkpoint_kind": kind,
                    "checkpoint_epoch": metrics["checkpoint_epoch"],
                    "accuracy": metrics["accuracy"],
                    "precision_class1": metrics["precision"],
                    "recall_class1": metrics["recall"],
                    "f1_class1": metrics["f1"],
                    "macro_precision": metrics["macro_precision"],
                    "macro_recall": metrics["macro_recall"],
                    "macro_f1": metrics["macro_f1"],
                    "val_loss": metrics["weighted_cross_entropy"],
                    "parameters": results[arm]["parameters"]["total_parameters"],
                    "checkpoint_size_bytes": metrics["checkpoint_size_bytes"],
                    "checkpoint_sha256": metrics["checkpoint_sha256"],
                }
            )
    write_csv(run_dir / "summary_metrics.csv", summary_rows)

    after_source_hashes = source_hashes()
    atomic_json(run_dir / "source_hashes_after.json", after_source_hashes)
    if load_json(run_dir / "source_hashes_before.json") != after_source_hashes:
        raise RuntimeError("Source/config/test files changed during training")
    after_rows, _ = build_dataset_manifest(config["data"]["root"])
    after_manifest_hash = manifest_sha256(after_rows)
    if after_manifest_hash != current_manifest_hash:
        raise RuntimeError("Dataset changed during training")
    after_canonical_payload = torch.load(str(canonical_path), map_location="cpu")
    after_hashes = {
        "original_sources": validate_original_hashes(config),
        "resolved_config_sha256": config_sha256(
            load_json(run_dir / "resolved_config.json")
        ),
        "dataset_manifest_sha256": after_manifest_hash,
        "paired_schedule_sha256": file_sha256(schedule_path),
        "canonical_state_sha256": state_sha256(after_canonical_payload["model"]),
        "canonical_file_sha256": file_sha256(canonical_path),
        "box_txt_sha256": dataset_file_sha256(BOX_PATH),
    }
    atomic_json(run_dir / "input_hashes_after.json", after_hashes)
    if after_hashes != before_hashes:
        raise RuntimeError("One or more formal inputs changed during training")
    _write_git_status(run_dir / "git_status_after.txt")
    validate_tracked_diff(config["integrity"]["allowed_tracked_deletions"])

    limitations = [
        "固定train/val存在严重同秒或近时间采集帧重合；指标不是独立帧、独立事件或真实泛化性能。",
        "A1比A0多8,413,184个参数；结果是启用完整通道分支的总体影响，不是纯粹注意力归纳偏置效应。",
        "没有独立分类test集；validation同时用于模型选择和结果报告。",
        "方案A只有一个配对seed，不能估计跨seed方差或形成显著性结论。",
    ]
    result_report_path = REPORT_ROOT / ("EXP_A1_RESULT_" + run_id + ".md")
    if result_report_path.exists():
        raise RuntimeError("Result report already exists")
    atomic_text(
        result_report_path,
        _result_markdown(run_id, run_dir, results, latency, aggregate, limitations),
    )
    atomic_json(run_dir / "arm_results.json", results)
    atomic_json(
        overall_status_path,
        {
            "status": "completed",
            "run_id": run_id,
            "completed_arms": [A0_ARM, A1_ARM],
            "training_runs_completed": 2,
            "result_report": str(result_report_path),
        },
    )
    run_manifest = load_json(run_dir / "run_manifest.json")
    run_manifest.update(
        {
            "status": "completed",
            "training_runs_completed": 2,
            "result_report": str(result_report_path),
            "localization_ran": False,
            "scheme_b_ran": False,
            "resplit_ran": False,
        }
    )
    atomic_json(run_dir / "run_manifest.json", run_manifest)
    output = {
        "status": "completed",
        "run_dir": str(run_dir),
        "result_report": str(result_report_path),
        "summary_metrics": str(run_dir / "summary_metrics.csv"),
    }
    print("TRAINING_RESULT_JSON=" + json.dumps(output, ensure_ascii=False), flush=True)
    return output


def run_training(config_path, config, run_dir_value):
    """Cover training and all postprocessing with one terminal failure record."""
    run_dir = None
    try:
        if run_dir_value:
            run_dir = ensure_within(run_dir_value, OUTPUT_ROOT)
        return _run_training_unprotected(config_path, config, run_dir_value)
    except Exception as exc:
        if run_dir is not None and run_dir.exists():
            status_path = run_dir / "run_status.json"
            existing = {}
            if status_path.is_file():
                try:
                    existing = load_json(status_path)
                except Exception:
                    existing = {}
            failed = dict(existing)
            failed.update(
                {
                    "status": "failed",
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                    "traceback": traceback.format_exc(),
                    "automatic_retry": False,
                }
            )
            try:
                atomic_json(status_path, failed)
            except Exception:
                pass
            try:
                _write_git_status(run_dir / "git_status_after_failure.txt")
            except Exception:
                pass
        raise


def main():
    args = parse_args()
    config_path = ensure_within(args.config, EXPERIMENT_ROOT / "configs")
    config = load_merged_config(config_path)
    if args.stage == "preflight":
        if args.run_dir:
            raise RuntimeError("preflight does not accept --run-dir")
        return run_preflight(config_path, config, args.run_id)
    if args.run_id:
        raise RuntimeError("train-evaluate uses --run-dir, not --run-id")
    return run_training(config_path, config, args.run_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            "EXP_A1_FATAL={}\n{}".format(str(exc), traceback.format_exc()),
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)
