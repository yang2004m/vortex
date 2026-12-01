"""Frozen EXP-A1 training and evaluation engine."""

from __future__ import print_function

import gc
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
import traceback
from pathlib import Path

from runtime_bootstrap import bootstrap_windows_conda_dlls

DLL_BOOTSTRAP = bootstrap_windows_conda_dlls()

import numpy as np
import PIL
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader
import torchvision
import timm

from dataset_contract import (
    CLASS_TO_IDX,
    SEMANTIC_ALIASES,
    FrozenEpochSampler,
    ManifestDataset,
    build_transforms,
)
from integrity import (
    OUTPUT_ROOT,
    atomic_json,
    atomic_torch_save,
    ensure_within,
    file_sha256,
)
from metrics import (
    assert_finite_metrics,
    metrics_from_predictions,
    plot_confusion,
    plot_training_curves,
    summarize_latencies_ms,
    write_csv,
)
from model_ablation import (
    A0_ARM,
    A0_DISPLAY_NAME,
    A1_ARM,
    A1_DISPLAY_NAME,
    build_arm_from_canonical,
    build_arm_structure,
    clone_state_dict,
    parameter_count,
    state_sha256,
)


ARM_DISPLAY = {A0_ARM: A0_DISPLAY_NAME, A1_ARM: A1_DISPLAY_NAME}


def set_strict_determinism(seed):
    if os.environ.get("PYTHONHASHSEED") != str(int(seed)):
        raise RuntimeError("PYTHONHASHSEED was not inherited as {}".format(seed))
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG is not frozen")
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    return {
        "seed": int(seed),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
    }


def environment_report(device):
    gpu = None
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        gpu = {
            "name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
            "compute_capability": [int(properties.major), int(properties.minor)],
        }
    return {
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
        "gpu": gpu,
        "dll_bootstrap": DLL_BOOTSTRAP,
        "process_environment": {
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
        },
    }


def select_device():
    if not torch.cuda.is_available():
        raise RuntimeError("EXP-A1 formal training requires the available CUDA GPU")
    return torch.device("cuda:0")


def _weighted_cross_entropy(logits, targets, class_weights):
    per_sample = functional.cross_entropy(
        logits, targets, weight=class_weights, reduction="none"
    )
    denominator = class_weights[targets].sum()
    if float(denominator.detach().item()) <= 0.0:
        raise RuntimeError("Weighted CE denominator is not positive")
    loss = per_sample.sum() / denominator
    return (
        loss,
        float(per_sample.detach().to(torch.float64).sum().item()),
        float(class_weights[targets].detach().to(torch.float64).sum().item()),
    )


def _gradients_are_finite(model):
    named_gradients = [
        (name, parameter.grad)
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    ]
    if not named_gradients:
        return True, None
    # Launch checks for every tensor, then synchronize only once in the normal
    # finite path. Per-parameter .item() would add >100 GPU synchronizations per
    # batch and materially distort the accepted runtime budget.
    flags = torch.stack(
        [torch.isfinite(gradient).all() for _name, gradient in named_gradients]
    )
    if bool(flags.all().item()):
        return True, None
    failing = (~flags).detach().cpu().tolist()
    for index, is_failing in enumerate(failing):
        if is_failing:
            return False, named_gradients[index][0]
    raise RuntimeError("Gradient finite-check reduction was inconsistent")


def _path_order_sha256(paths):
    return hashlib.sha256("\n".join(paths).encode("utf-8")).hexdigest().upper()


def make_loaders(rows, schedule, config):
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    train_transform, val_transform = build_transforms(
        image_size=config["model"]["image_size"],
        color_jitter=config["transforms"]["color_jitter"]["brightness"],
    )
    train_dataset = ManifestDataset(train_rows, train_transform, schedule=schedule)
    val_dataset = ManifestDataset(val_rows, val_transform, schedule=None)
    sampler = FrozenEpochSampler(schedule)
    training = config["training"]
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        sampler=sampler,
        shuffle=False,
        num_workers=int(training["num_workers"]),
        pin_memory=bool(training["pin_memory"]),
        drop_last=bool(training["drop_last"]),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )
    if len(train_loader) != 548 or len(val_loader) != 137:
        raise RuntimeError(
            "Loader length mismatch: train={}, val={}".format(
                len(train_loader), len(val_loader)
            )
        )
    return train_dataset, val_dataset, sampler, train_loader, val_loader


def evaluate_model(model, loader, device, class_weights, collect_predictions):
    model.eval()
    true_labels = []
    predicted_labels = []
    prediction_rows = []
    loss_numerator = 0.0
    loss_denominator = 0.0
    with torch.inference_mode():
        for inputs, targets, relative_paths, sha256_values in loader:
            inputs = inputs.to(device, non_blocking=False)
            targets = targets.to(device, non_blocking=False)
            logits = model(inputs)
            if tuple(logits.shape) != (targets.shape[0], 2):
                raise RuntimeError("Unexpected logits shape: {}".format(tuple(logits.shape)))
            if not bool(torch.isfinite(logits).all().item()):
                raise RuntimeError("Validation logits contain NaN/Inf")
            _, numerator, denominator = _weighted_cross_entropy(
                logits, targets, class_weights
            )
            loss_numerator += numerator
            loss_denominator += denominator
            probabilities = torch.softmax(logits, dim=1)
            predictions = logits.argmax(dim=1)
            target_cpu = targets.detach().cpu().tolist()
            prediction_cpu = predictions.detach().cpu().tolist()
            true_labels.extend(int(value) for value in target_cpu)
            predicted_labels.extend(int(value) for value in prediction_cpu)
            if collect_predictions:
                logits_cpu = logits.detach().cpu().tolist()
                probabilities_cpu = probabilities.detach().cpu().tolist()
                for index, relative_path in enumerate(relative_paths):
                    true_id = int(target_cpu[index])
                    predicted_id = int(prediction_cpu[index])
                    prediction_rows.append(
                        {
                            "relative_path": str(relative_path),
                            "sha256": str(sha256_values[index]),
                            "true_id": true_id,
                            "true_directory_name": str(true_id),
                            "true_semantic_alias": SEMANTIC_ALIASES[str(true_id)],
                            "predicted_id": predicted_id,
                            "predicted_directory_name": str(predicted_id),
                            "predicted_semantic_alias": SEMANTIC_ALIASES[str(predicted_id)],
                            "logit_0": float(logits_cpu[index][0]),
                            "logit_1": float(logits_cpu[index][1]),
                            "probability_0": float(probabilities_cpu[index][0]),
                            "probability_1": float(probabilities_cpu[index][1]),
                            "correct": int(true_id == predicted_id),
                        }
                    )
    metrics = metrics_from_predictions(true_labels, predicted_labels)
    metrics["weighted_cross_entropy"] = (
        loss_numerator / loss_denominator if loss_denominator else 0.0
    )
    assert_finite_metrics(metrics)
    if metrics["total"] != len(loader.dataset):
        raise RuntimeError("Evaluation did not consume the full dataset")
    if collect_predictions:
        paths = [row["relative_path"] for row in prediction_rows]
        if len(paths) != len(set(paths)):
            raise RuntimeError("Prediction rows contain duplicate paths")
    return metrics, prediction_rows


def _checkpoint_payload(
    model,
    arm,
    seed,
    epoch,
    kind,
    metrics,
    config,
    provenance,
):
    return {
        "model": clone_state_dict(model.state_dict()),
        "experiment_id": "EXP-A1",
        "scheme": "A",
        "arm": arm,
        "display_name": ARM_DISPLAY[arm],
        "seed": int(seed),
        "epoch_one_based": int(epoch),
        "checkpoint_kind": kind,
        "validation_metrics": metrics,
        "config": config,
        "class_to_idx": CLASS_TO_IDX,
        "semantic_aliases": SEMANTIC_ALIASES,
        "class_weights": config["training"]["class_weights"],
        "provenance": provenance,
    }


def _save_checkpoint(
    model,
    arm,
    seed,
    epoch,
    kind,
    metrics,
    config,
    provenance,
    destination,
    temporary_root,
):
    payload = _checkpoint_payload(
        model, arm, seed, epoch, kind, metrics, config, provenance
    )
    return atomic_torch_save(
        torch, payload, destination, temporary_root=temporary_root
    )


def _load_new_checkpoint(arm, path, device):
    path = ensure_within(path, OUTPUT_ROOT)
    payload = torch.load(str(path), map_location="cpu")
    if payload.get("arm") != arm or payload.get("experiment_id") != "EXP-A1":
        raise RuntimeError("Checkpoint provenance mismatch: {}".format(path))
    model = build_arm_structure(arm)
    incompatible = model.load_state_dict(payload["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError("New checkpoint strict reload failed")
    model.to(device)
    model.eval()
    return model, payload


def _write_prediction_artifacts(arm_dir, prefix, metrics, prediction_rows):
    atomic_json(arm_dir / (prefix + "_metrics.json"), metrics)
    write_csv(arm_dir / (prefix + "_predictions.csv"), prediction_rows)
    matrix = metrics["confusion_matrix_true_rows_pred_columns"]
    write_csv(
        arm_dir / (prefix + "_confusion_matrix.csv"),
        [
            {"true_class": 0, "pred_0": matrix[0][0], "pred_1": matrix[0][1]},
            {"true_class": 1, "pred_0": matrix[1][0], "pred_1": matrix[1][1]},
        ],
        fieldnames=["true_class", "pred_0", "pred_1"],
    )
    plot_confusion(
        matrix,
        arm_dir / (prefix + "_confusion_matrix.png"),
        "{} - {}".format(ARM_DISPLAY[metrics["arm"]], prefix),
    )


def train_arm(
    arm,
    seed,
    canonical_state,
    rows,
    schedule,
    config,
    arm_dir,
    temporary_root,
    provenance,
):
    arm_dir = ensure_within(arm_dir, OUTPUT_ROOT)
    arm_dir.mkdir(parents=True, exist_ok=False)
    status_path = arm_dir / "run_status.json"
    atomic_json(
        status_path,
        {
            "status": "running",
            "arm": arm,
            "display_name": ARM_DISPLAY[arm],
            "seed": int(seed),
            "completed_epoch": 0,
        },
    )
    set_strict_determinism(seed)
    model = build_arm_from_canonical(arm, canonical_state)
    counts = parameter_count(model)
    expected = config["model"]["expected_parameters"][arm]
    if counts["total"] != int(expected) or counts["trainable"] != int(expected):
        raise RuntimeError("Parameter gate failed for {}: {}".format(arm, counts))
    initial_state_hash = state_sha256(model.state_dict())
    device = select_device()
    model.to(device)

    train_dataset, _, sampler, train_loader, val_loader = make_loaders(
        rows, schedule, config
    )
    training = config["training"]
    class_weights = torch.tensor(
        training["class_weights"], dtype=torch.float32, device=device
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        betas=tuple(float(value) for value in training["betas"]),
        eps=float(training["epsilon"]),
        weight_decay=float(training["weight_decay"]),
        amsgrad=bool(training["amsgrad"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(training["scheduler_t_max"]),
        eta_min=float(training["scheduler_eta_min"]),
        last_epoch=-1,
    )
    scaler_config = training["grad_scaler"]
    scaler = torch.cuda.amp.GradScaler(
        enabled=bool(training["amp"]),
        init_scale=float(scaler_config["init_scale"]),
        growth_factor=float(scaler_config["growth_factor"]),
        backoff_factor=float(scaler_config["backoff_factor"]),
        growth_interval=int(scaler_config["growth_interval"]),
    )
    epoch_rows = []
    best_correct = -1
    best_epoch = None
    best_checkpoint_path = arm_dir / (
        "exp_a1_{}_seed{:04d}_best.pth".format(arm, int(seed))
    )
    final_checkpoint_path = arm_dir / (
        "exp_a1_{}_seed{:04d}_final.pth".format(arm, int(seed))
    )
    checkpoint_records = {}
    total_amp_skipped_steps = 0
    consecutive_amp_skipped_steps = 0
    sorted_train_paths = [
        row["relative_path"]
        for row in sorted(
            [row for row in rows if row["split"] == "train"],
            key=lambda row: row["relative_path"],
        )
    ]

    for epoch in range(1, int(training["epochs"]) + 1):
        epoch_started = time.time()
        train_dataset.set_epoch(epoch)
        sampler.set_epoch(epoch)
        expected_order = schedule["schedule"][epoch - 1]["order"]
        expected_paths = [sorted_train_paths[index] for index in expected_order]
        used_lr = float(optimizer.param_groups[0]["lr"])
        model.train()
        train_true = []
        train_predicted = []
        actual_paths = []
        train_loss_numerator = 0.0
        train_loss_denominator = 0.0
        batch_count = 0
        epoch_amp_skipped_steps = 0
        for batch_index, batch in enumerate(train_loader, start=1):
            inputs, targets, relative_paths, _sha256_values = batch
            batch_count += 1
            actual_paths.extend(str(value) for value in relative_paths)
            inputs = inputs.to(device, non_blocking=False)
            targets = targets.to(device, non_blocking=False)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(training["amp"])):
                logits = model(inputs)
                if not bool(torch.isfinite(logits).all().item()):
                    raise RuntimeError(
                        "Non-finite logits at epoch {}, batch {}".format(
                            epoch, batch_index
                        )
                    )
                loss, numerator, denominator = _weighted_cross_entropy(
                    logits, targets, class_weights
                )
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(
                    "Non-finite loss at epoch {}, batch {}".format(epoch, batch_index)
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gradients_finite, first_nonfinite_gradient = _gradients_are_finite(model)
            scale_before = float(scaler.get_scale())
            scaler.step(optimizer)
            scaler.update()
            scale_after = float(scaler.get_scale())
            if gradients_finite:
                consecutive_amp_skipped_steps = 0
            else:
                total_amp_skipped_steps += 1
                epoch_amp_skipped_steps += 1
                consecutive_amp_skipped_steps += 1
                if scale_after >= scale_before:
                    raise RuntimeError(
                        "GradScaler did not back off after non-finite gradient {}".format(
                            first_nonfinite_gradient
                        )
                    )
                if consecutive_amp_skipped_steps > int(
                    scaler_config["max_consecutive_skipped_steps"]
                ):
                    raise RuntimeError(
                        "Exceeded {} consecutive AMP skipped steps".format(
                            scaler_config["max_consecutive_skipped_steps"]
                        )
                    )
            if gradients_finite and scale_after < scale_before:
                raise RuntimeError(
                    "GradScaler reduced scale despite finite-gradient gate at epoch {}, batch {}".format(
                        epoch, batch_index
                    )
                )
            train_loss_numerator += numerator
            train_loss_denominator += denominator
            predictions = logits.detach().argmax(dim=1)
            train_true.extend(int(value) for value in targets.detach().cpu().tolist())
            train_predicted.extend(
                int(value) for value in predictions.detach().cpu().tolist()
            )
        if batch_count != 548 or len(actual_paths) != 4380:
            raise RuntimeError(
                "Training coverage mismatch at epoch {}: batches={}, samples={}".format(
                    epoch, batch_count, len(actual_paths)
                )
            )
        if actual_paths != expected_paths:
            raise RuntimeError("Actual sample order differs from frozen schedule")
        train_metrics = metrics_from_predictions(train_true, train_predicted)
        train_metrics["weighted_cross_entropy"] = (
            train_loss_numerator / train_loss_denominator
        )

        val_metrics, _ = evaluate_model(
            model, val_loader, device, class_weights, collect_predictions=False
        )
        val_correct = int(val_metrics["correct"])
        improved = val_correct > best_correct
        if improved:
            best_correct = val_correct
            best_epoch = epoch
            checkpoint_records["best"] = _save_checkpoint(
                model,
                arm,
                seed,
                epoch,
                "best",
                val_metrics,
                config,
                provenance,
                best_checkpoint_path,
                temporary_root,
            )
        scheduler.step()
        next_lr = float(optimizer.param_groups[0]["lr"])
        epoch_row = {
            "epoch": epoch,
            "used_lr": used_lr,
            "next_lr": next_lr,
            "train_loss": train_metrics["weighted_cross_entropy"],
            "train_accuracy": train_metrics["accuracy"],
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_correct": train_metrics["correct"],
            "val_loss": val_metrics["weighted_cross_entropy"],
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_correct": val_metrics["correct"],
            "best_so_far": int(improved),
            "sample_order_sha256": _path_order_sha256(actual_paths),
            "augmentation_schedule_sha256": schedule["schedule"][epoch - 1][
                "augmentation_sha256"
            ],
            "amp_skipped_steps": epoch_amp_skipped_steps,
            "amp_total_skipped_steps": total_amp_skipped_steps,
            "amp_scale_end": float(scaler.get_scale()),
            "duration_seconds": time.time() - epoch_started,
        }
        epoch_rows.append(epoch_row)
        write_csv(arm_dir / "epoch_metrics.csv", epoch_rows)
        atomic_json(
            status_path,
            {
                "status": "running",
                "arm": arm,
                "display_name": ARM_DISPLAY[arm],
                "seed": int(seed),
                "completed_epoch": epoch,
                "best_epoch": best_epoch,
                "best_val_correct": best_correct,
                "amp_total_skipped_steps": total_amp_skipped_steps,
            },
        )
        print(
            "[{}] Epoch {:03d}/100 used_lr={:.8e} train_loss={:.6f} "
            "train_acc={:.4%} val_loss={:.6f} val_acc={:.4%} "
            "best_epoch={} time={:.1f}s".format(
                arm,
                epoch,
                used_lr,
                train_metrics["weighted_cross_entropy"],
                train_metrics["accuracy"],
                val_metrics["weighted_cross_entropy"],
                val_metrics["accuracy"],
                best_epoch,
                epoch_row["duration_seconds"],
            ),
            flush=True,
        )

    final_val_metrics, _ = evaluate_model(
        model, val_loader, device, class_weights, collect_predictions=False
    )
    checkpoint_records["final"] = _save_checkpoint(
        model,
        arm,
        seed,
        int(training["epochs"]),
        "final",
        final_val_metrics,
        config,
        provenance,
        final_checkpoint_path,
        temporary_root,
    )

    # Reload both saved checkpoints with strict=True before formal evaluation.
    del optimizer, scheduler, scaler, model
    gc.collect()
    torch.cuda.empty_cache()
    formal_results = {}
    for kind, checkpoint_path in (
        ("best", best_checkpoint_path),
        ("final", final_checkpoint_path),
    ):
        formal_model, payload = _load_new_checkpoint(arm, checkpoint_path, device)
        _train_ds, _val_ds, _sampler, _train_loader, formal_val_loader = make_loaders(
            rows, schedule, config
        )
        metrics, prediction_rows = evaluate_model(
            formal_model,
            formal_val_loader,
            device,
            class_weights,
            collect_predictions=True,
        )
        metrics.update(
            {
                "arm": arm,
                "display_name": ARM_DISPLAY[arm],
                "seed": int(seed),
                "checkpoint_kind": kind,
                "checkpoint_epoch": int(payload["epoch_one_based"]),
                "checkpoint_sha256": file_sha256(checkpoint_path),
                "checkpoint_size_bytes": int(checkpoint_path.stat().st_size),
                "strict_reload": True,
            }
        )
        _write_prediction_artifacts(arm_dir, kind, metrics, prediction_rows)
        formal_results[kind] = metrics
        del formal_model
        gc.collect()
        torch.cuda.empty_cache()

    plot_training_curves(
        arm_dir / "epoch_metrics.csv", arm_dir / "training_validation_curves.png"
    )
    parameter_report = {
        "arm": arm,
        "display_name": ARM_DISPLAY[arm],
        "total_parameters": counts["total"],
        "trainable_parameters": counts["trainable"],
        "initial_state_sha256": initial_state_hash,
        "state_key_count": int(config["model"]["expected_state_keys"][arm]),
    }
    atomic_json(arm_dir / "parameter_report.json", parameter_report)
    atomic_json(arm_dir / "checkpoint_manifest.json", checkpoint_records)
    atomic_json(
        status_path,
        {
            "status": "completed",
            "arm": arm,
            "display_name": ARM_DISPLAY[arm],
            "seed": int(seed),
            "completed_epoch": int(training["epochs"]),
            "best_epoch": int(best_epoch),
            "best_val_correct": int(best_correct),
            "amp_total_skipped_steps": int(total_amp_skipped_steps),
            "best_checkpoint": str(best_checkpoint_path),
            "final_checkpoint": str(final_checkpoint_path),
        },
    )
    return {
        "arm": arm,
        "display_name": ARM_DISPLAY[arm],
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best": formal_results["best"],
        "final": formal_results["final"],
        "parameters": parameter_report,
        "checkpoints": checkpoint_records,
        "output_directory": str(arm_dir),
    }


def benchmark_paired_latency(
    a0_checkpoint,
    a1_checkpoint,
    first_val_row,
    config,
    output_path,
):
    device = select_device()
    _, val_transform = build_transforms(
        image_size=config["model"]["image_size"],
        color_jitter=config["transforms"]["color_jitter"]["brightness"],
    )
    from PIL import Image

    with Image.open(first_val_row["absolute_path"]) as source:
        input_tensor = val_transform(source.convert("RGB")).unsqueeze(0).to(device)
    models = {}
    for arm, checkpoint in (
        (A0_ARM, Path(a0_checkpoint)),
        (A1_ARM, Path(a1_checkpoint)),
    ):
        model, _payload = _load_new_checkpoint(arm, checkpoint, device)
        model.eval()
        models[arm] = model
    warmup = int(config["evaluation"]["latency_warmup"])
    repetitions = int(config["evaluation"]["latency_repetitions"])
    observations = {A0_ARM: [], A1_ARM: []}
    with torch.inference_mode():
        for _ in range(warmup):
            for arm in (A0_ARM, A1_ARM):
                output = models[arm](input_tensor)
                if not bool(torch.isfinite(output).all().item()):
                    raise RuntimeError("Latency warmup produced non-finite output")
        torch.cuda.synchronize(device)
        for index in range(repetitions):
            order = (A0_ARM, A1_ARM) if index % 2 == 0 else (A1_ARM, A0_ARM)
            for arm in order:
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                output = models[arm](input_tensor)
                torch.cuda.synchronize(device)
                observations[arm].append((time.perf_counter() - started) * 1000.0)
                if not bool(torch.isfinite(output).all().item()):
                    raise RuntimeError("Latency benchmark produced non-finite output")
    report = {
        "input_relative_path": first_val_row["relative_path"],
        "input_sha256": first_val_row["sha256"],
        "input_shape": [1, 1, 440, 440],
        "precision": "float32",
        "warmup_per_model": warmup,
        "repetitions_per_model": repetitions,
        "interleaved": True,
        "includes_decode": False,
        "includes_preprocess": False,
        "includes_host_to_device": False,
        A0_ARM: summarize_latencies_ms(observations[A0_ARM]),
        A1_ARM: summarize_latencies_ms(observations[A1_ARM]),
    }
    atomic_json(output_path, report)
    del models
    gc.collect()
    torch.cuda.empty_cache()
    return report


def failure_record(path, arm, exc, epoch=None):
    value = {
        "status": "failed",
        "arm": arm,
        "epoch": epoch,
        "exception_type": type(exc).__name__,
        "exception": str(exc),
        "traceback": traceback.format_exc(),
    }
    atomic_json(path, value)
    return value
