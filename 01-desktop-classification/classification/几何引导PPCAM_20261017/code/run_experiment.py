"""Signed, resumable paired fine-tuning pilot. Inputs and legacy code are read-only."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "2026")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import contextlib
import gc
import hashlib
import json
import platform
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
OLD_CODE = PROJECT / "补充实验_任务1_2_4_5" / "code"
sys.path.insert(0, str(OLD_CODE))
import numpy as np
import torch
from torch.utils.data import DataLoader
import training as legacy
from backbone_variants import state_sha256


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return legacy.file_sha256(path)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    legacy.atomic_json(path, value)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_save(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_torch(path):
    with Path(path).open("rb") as stream:
        return torch.load(stream, map_location="cpu", weights_only=False)


def configuration():
    return read_json(ROOT / "config.json")


def configure_runtime(config):
    torch.set_num_threads(config["torch_threads"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config["deterministic"]
    torch.use_deterministic_algorithms(config["deterministic"])


def tracked_paths():
    paths = list((ROOT / "code").glob("*.py")) + [ROOT / "config.json"]
    paths += list((PROJECT / "VIT" / "models").glob("*.py"))
    paths += [OLD_CODE / name for name in ("training.py", "backbone_variants.py", "map_evaluation.py")]
    paths += [PROJECT / "codex" / "experiments" / "pilot_39" / "code" / "localization_protocol.py"]
    paths += [PROJECT / "补充实验_任务1_2_4_5" / "labels" / "strong_arc_negatives.csv"]
    paths += [PROJECT / "补充实验_任务1_2_4_5" / "protocol.json"]
    paths += [PROJECT / "data" / "Aurora" / "box.txt"]
    paths += [path for path in (PROJECT / "data" / "Aurora" / "loc_test").rglob("*")
              if path.is_file() and path.suffix.lower() in legacy.IMAGE_SUFFIXES]
    figure_helpers = Path(r"C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts")
    paths += [figure_helpers / name for name in ("export_figure.py", "visual_qa.py")]
    return sorted(set(p.resolve() for p in paths), key=str)


def current_sources():
    return {str(p): sha(p) for p in tracked_paths()}


def manifest():
    config = configuration()
    data_root = read_json(PROJECT / "补充实验_任务1_2_4_5" / "protocol.json")["classification_data_root"]
    rows = legacy.scan_existing_split(data_root)
    counts = {split: sum(r["split"] == split for r in rows) for split in ("train", "val")}
    assert counts == {"train": config["train_samples"], "val": config["validation_samples"]}, counts
    digest = legacy.input_digest(rows)
    if digest != config["expected_data_sha256"]:
        raise RuntimeError("Data identity changed; preserve originals and investigate")
    return rows, digest


def verify_binding(check_data=False):
    binding = read_json(ROOT / "results" / "binding.json")
    if current_sources() != binding["source_sha256"]:
        raise RuntimeError("Frozen source/config changed; continuation rejected")
    if sha(ROOT / "review" / "p1_acceptance.json") != binding["p1_sha256"]:
        raise RuntimeError("Independent acceptance record changed")
    config = configuration()
    if sha(config["source_checkpoint"]) != config["source_checkpoint_sha256"]:
        raise RuntimeError("Original source checkpoint hash mismatch")
    rows = None
    if check_data:
        rows, digest = manifest()
        if digest != binding["data_sha256"]:
            raise RuntimeError("Frozen data changed; continuation rejected")
    return binding, rows


def preflight(freeze=False):
    config = configuration()
    configure_runtime(config)
    rows, digest = manifest()
    checkpoint_sha = sha(config["source_checkpoint"])
    assert checkpoint_sha == config["source_checkpoint_sha256"], checkpoint_sha
    import PIL, scipy, torchvision, timm
    record = dict(at=now(), python=sys.version, executable=sys.executable,
        platform=platform.platform(), torch=torch.__version__, torchvision=torchvision.__version__,
        numpy=np.__version__, scipy=scipy.__version__, pillow=PIL.__version__, timm=timm.__version__,
        cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        input_samples=len(rows), train=config["train_samples"], val=config["validation_samples"],
        data_sha256=digest, source_checkpoint_sha256=checkpoint_sha,
        source_sha256=current_sources(), original_data_read_only=True, temporal_modeling=False)
    write_json(ROOT / "checks" / "environment_and_inputs.json", record)
    legacy.write_csv(ROOT / "results" / "input_manifest.csv", rows)
    if freeze:
        approval = read_json(ROOT / "review" / "p1_acceptance.json")
        if approval.get("status") != "PASS":
            raise RuntimeError("Independent P1 acceptance is required before full training")
        if (approval.get("source_sha256") != current_sources()
                or approval.get("data_sha256") != digest
                or approval.get("source_checkpoint_sha256") != checkpoint_sha):
            raise RuntimeError("P1 acceptance is stale or is not bound to these sources and inputs")
        new_binding = dict(data_sha256=digest, source_sha256=current_sources(),
                           source_checkpoint_sha256=checkpoint_sha, p1_sha256=sha(ROOT / "review" / "p1_acceptance.json"))
        bound_path = ROOT / "results" / "binding.json"
        if bound_path.exists() and read_json(bound_path) != new_binding:
            raise RuntimeError("Existing binding differs; do not bypass source signatures")
        write_json(bound_path, new_binding)
    print(json.dumps(dict(status="preflight_passed", samples=len(rows), frozen=freeze), ensure_ascii=False), flush=True)
    return rows


@contextlib.contextmanager
def run_lock():
    import msvcrt
    path = ROOT / "results" / "run.lock"
    handle = path.open("a+b")
    try:
        if path.stat().st_size == 0:
            handle.write(b"0"); handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except BaseException:
        handle.close()
        raise RuntimeError("An experiment process already holds the run lock")
    try:
        yield
    finally:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        handle.close()


def geometry_strength(epoch, config):
    fraction = min(1.0, max(0.0, (epoch - 1) / max(config["geometry_warmup_epochs"] - 1, 1)))
    return config["maximum_geometry_strength"] * fraction


def step(model, inputs, targets, optimizer, scaler, weights, config, device):
    targets = targets.to(device)
    inputs = inputs.to(device)
    denominator = weights[targets].sum()
    retries = 0
    rng_before = legacy._rng_state()
    while True:
        if retries:
            legacy._restore_rng(rng_before)
        optimizer.zero_grad(set_to_none=True)
        logits_parts, ce_total, auxiliary_total = [], 0.0, 0.0
        auxiliary_terms = {}
        for start in range(0, len(targets), config["microbatch_size"]):
            xx, yy = inputs[start:start + config["microbatch_size"]], targets[start:start + config["microbatch_size"]]
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=config["amp"] and device.type == "cuda"):
                bundle = model.forward_bundle(xx, return_maps=False)
                logits = bundle["logits"]
                ce = torch.nn.functional.cross_entropy(logits, yy, weight=weights, reduction="sum") / denominator
                losses = model.geom_loss(bundle)
                aux = losses["total"]
                micro_fraction = len(yy) / len(targets)
                loss = ce + config["auxiliary_loss_weight"] * aux * micro_fraction
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("Non-finite loss")
            scaler.scale(loss).backward()
            ce_total += float(ce.detach())
            auxiliary_total += float(aux.detach()) * micro_fraction
            for key, value in losses.items():
                auxiliary_terms[key] = auxiliary_terms.get(key, 0.0) + float(value.detach()) * micro_fraction
            logits_parts.append(logits.detach())
        scaler.unscale_(optimizer)
        flags = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
        finite = bool(torch.stack(flags).all().item()) if flags else False
        if finite:
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"]))
            if not np.isfinite(gradient_norm):
                raise FloatingPointError("Gradient norm overflow during clipping")
            clipped_flags = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
            if not bool(torch.stack(clipped_flags).all().item()):
                raise FloatingPointError("Non-finite gradient after clipping")
            scaler.step(optimizer); scaler.update()
            return dict(logits=torch.cat(logits_parts), ce=ce_total, auxiliary=auxiliary_total,
                        ce_numerator=ce_total * float(denominator), ce_denominator=float(denominator),
                        auxiliary_terms=auxiliary_terms, retries=retries, gradient_norm=gradient_norm)
        if not scaler.is_enabled() or retries >= 8:
            raise FloatingPointError("Non-finite gradient after AMP retries")
        scaler.step(optimizer); scaler.update()
        retries += 1


def train_arm(arm, rows, binding):
    from geometry_model import build_model, load_checkpoint
    config = configuration()
    configure_runtime(config)
    directory = ROOT / "results" / "training" / arm
    directory.mkdir(parents=True, exist_ok=True)
    status_path, latest_path = directory / "run_status.json", directory / "latest.pt"
    identity = dict(arm=arm, config=config, binding=binding)
    device = torch.device(config["device"])
    train_rows, val_rows = ([r for r in rows if r["split"] == split] for split in ("train", "val"))
    train_ds = legacy.PairedDataset(train_rows, True, config["seed"])
    val_loader = DataLoader(legacy.PairedDataset(val_rows), batch_size=config["microbatch_size"],
                            shuffle=False, num_workers=0)
    counts = np.bincount([r["class_id"] for r in train_rows], minlength=2)
    weights = torch.tensor(len(train_rows) / (2 * counts), dtype=torch.float32, device=device)
    model = build_model(checkpoint=config["source_checkpoint"], arm=arm, seed=config["seed"], device=device)
    model.set_geometry_strength(0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=config["minimum_lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"] and device.type == "cuda")
    initial_state = state_sha256(model.state_dict())
    history, start_epoch, best_correct, best_epoch, amp_retries = [], 1, -1, 0, 0

    def payload(epoch, metrics):
        return dict(model=model.state_dict(), arm=arm, seed=config["seed"], epoch=epoch,
            config=config, identity=identity, metadata=dict(geometry_strength=float(model.geometry_strength),
                initial_state_sha256=initial_state, source_checkpoint_sha256=config["source_checkpoint_sha256"],
                data_sha256=binding["data_sha256"], source_sha256=binding["source_sha256"]), metrics=metrics)

    if latest_path.exists():
        checkpoint = load_torch(latest_path)
        if checkpoint["identity"] != identity:
            raise RuntimeError("Resume identity mismatch")
        model.load_state_dict(checkpoint["model"], strict=True)
        model.set_geometry_strength(checkpoint["metadata"]["geometry_strength"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        initial_state = checkpoint["metadata"]["initial_state_sha256"]
        history, start_epoch = checkpoint["history"], checkpoint["epoch"] + 1
        best_correct, best_epoch = checkpoint["best_correct"], checkpoint["best_epoch"]
        amp_retries = checkpoint["total_amp_retries"]
        best_snapshot = checkpoint["best_snapshot"]
        expected_epochs = list(range(1, checkpoint["epoch"] + 1))
        if [item["epoch"] for item in history] != expected_epochs or any(item["train_samples"] != config["train_samples"] for item in history):
            raise RuntimeError("Resume journal has incomplete epoch/sample coverage")
        # latest is the authoritative epoch transaction. Preserve an interrupted
        # best artifact before repairing it from the exact journal snapshot.
        best_path = directory / "best.pt"
        best_needs_repair = not best_path.exists()
        if best_path.exists():
            previous_best = load_torch(best_path)
            best_needs_repair = (previous_best["epoch"] != best_snapshot["epoch"]
                or state_sha256(previous_best["model"]) != state_sha256(best_snapshot["model"]))
            del previous_best
        if best_needs_repair:
            if best_path.exists():
                preserved = directory / f"best_interrupted_{time.time_ns()}.pt"
                os.replace(best_path, preserved)
            atomic_save(best_path, best_snapshot)
        legacy.write_csv(directory / "epoch_metrics.csv", history)
        if checkpoint["epoch"] == config["epochs"]:
            restored_final = {key: checkpoint[key] for key in ("model", "arm", "seed", "epoch", "config", "identity", "metadata", "metrics")}
            final_path = directory / "final.pt"
            if not final_path.exists():
                atomic_save(final_path, restored_final)
            else:
                existing_final = load_torch(final_path)
                if (existing_final["epoch"] != config["epochs"] or existing_final["identity"] != identity
                        or state_sha256(existing_final["model"]) != state_sha256(checkpoint["model"])):
                    raise RuntimeError("Final checkpoint differs from the authoritative epoch journal")
                del existing_final
        legacy._restore_rng(checkpoint["rng"])
        if status_path.exists() and read_json(status_path).get("status") == "completed":
            completed_status = read_json(status_path)
            if (sha(directory / "final.pt") != completed_status["final_checkpoint_sha256"]
                    or sha(directory / "best.pt") != completed_status["best_checkpoint_sha256"]
                    or len(history) != config["epochs"]):
                raise RuntimeError("Completed checkpoint has changed")
            return read_json(status_path)
    else:
        zero_metrics, zero_predictions = legacy.evaluate_model(model, val_loader, device, weights, True)
        if zero_metrics["correct"] != 885:
            raise RuntimeError(f"Epoch-zero oracle mismatch: expected 885 correct, got {zero_metrics['correct']}")
        write_json(directory / "epoch_zero_metrics.json", zero_metrics)
        legacy.write_csv(directory / "epoch_zero_predictions.csv", zero_predictions)
        best_correct = zero_metrics["correct"]
        best_snapshot = payload(0, zero_metrics)
        best_snapshot["model"] = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        atomic_save(directory / "best.pt", best_snapshot)
        write_json(directory / "initialization.json", dict(initial_state_sha256=initial_state,
            source_checkpoint_sha256=config["source_checkpoint_sha256"], seed=config["seed"],
            original_checkpoint_epoch=96, initial_classification=zero_metrics, class_counts=counts.tolist(),
            class_weights=weights.cpu().tolist(), parameters=sum(p.numel() for p in model.parameters())))

    for epoch in range(start_epoch, config["epochs"] + 1):
        verify_binding(False)
        if (ROOT / "STOP_AFTER_EPOCH").exists():
            write_json(status_path, dict(status="paused", arm=arm, completed_epoch=epoch - 1, at=now()))
            raise InterruptedError("User stop marker present; checkpoint retained")
        began = time.perf_counter()
        used_lr = float(optimizer.param_groups[0]["lr"])
        model.set_geometry_strength(geometry_strength(epoch, config) if arm == "geometry" else 0.0)
        model.train(); train_ds.epoch = epoch
        order = legacy.epoch_order(len(train_ds), config["seed"], epoch)
        loader = DataLoader(train_ds, batch_size=config["batch_size"], sampler=order, num_workers=0, drop_last=False)
        truth, predicted, seen = [], [], []
        totals = dict(ce=0.0, auxiliary=0.0, gradient_norm=0.0)
        ce_numerator, ce_denominator = 0.0, 0.0
        auxiliary_terms, retry_count, sample_count = {}, 0, 0
        for step_index, (inputs, targets, paths, _hashes) in enumerate(loader, 1):
            result = step(model, inputs, targets, optimizer, scaler, weights, config, device)
            ce_numerator += result["ce_numerator"]
            ce_denominator += result["ce_denominator"]
            count = len(targets); sample_count += count
            for key in totals:
                totals[key] += result[key] * count
            for key, value in result["auxiliary_terms"].items():
                auxiliary_terms[key] = auxiliary_terms.get(key, 0.0) + value * count
            retry_count += result["retries"]
            truth.extend(targets.tolist()); predicted.extend(result["logits"].argmax(1).cpu().tolist())
            seen.extend(paths)
            if step_index == 1 or step_index % 50 == 0:
                write_json(status_path, dict(status="running", arm=arm, completed_epoch=epoch - 1,
                    current_epoch=epoch, total_epochs=config["epochs"], step=step_index, total_steps=len(loader),
                    samples_this_epoch=sample_count, geometry_strength=float(model.geometry_strength),
                    best_epoch=best_epoch, best_accuracy=best_correct / len(val_rows), updated_at=now()))
        if seen != [train_ds.rows[index]["relative_path"] for index in order] or sample_count != config["train_samples"]:
            raise RuntimeError("Epoch sample coverage/order mismatch")
        metrics, _ = legacy.evaluate_model(model, val_loader, device, weights, False)
        scheduler.step(); amp_retries += retry_count
        train_metrics = legacy.metrics_from_predictions(truth, predicted)
        improved = metrics["correct"] > best_correct
        if improved:
            best_correct, best_epoch = metrics["correct"], epoch
        record = dict(epoch=epoch, arm=arm, train_samples=sample_count, val_samples=len(val_rows),
            train_accuracy=train_metrics["accuracy"], train_ce=ce_numerator / ce_denominator,
            auxiliary_loss=totals["auxiliary"] / sample_count,
            mean_gradient_norm=totals["gradient_norm"] / sample_count, val_accuracy=metrics["accuracy"],
            val_correct=metrics["correct"], val_f1=metrics["f1"], val_loss=metrics["loss"],
            used_lr=used_lr, next_lr=float(optimizer.param_groups[0]["lr"]),
            geometry_strength=float(model.geometry_strength), duration_seconds=time.perf_counter() - began,
            sample_order_sha256=hashlib.sha256("\n".join(seen).encode()).hexdigest(),
            augmentation_schedule_sha256=hashlib.sha256("\n".join(str(legacy._derived_seed(config["seed"], epoch, r["relative_path"]))
                for r in train_ds.rows).encode()).hexdigest(), amp_retries=retry_count, best_epoch=best_epoch)
        record.update({f"aux_{key}": value / sample_count for key, value in auxiliary_terms.items()})
        history.append(record)
        checkpoint = payload(epoch, metrics)
        if improved:
            best_snapshot = dict(checkpoint, model={key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
        latest = dict(checkpoint, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(), rng=legacy._rng_state(), history=history,
            best_correct=best_correct, best_epoch=best_epoch, total_amp_retries=amp_retries, best_snapshot=best_snapshot)
        atomic_save(latest_path, latest)
        if improved:
            atomic_save(directory / "best.pt", best_snapshot)
        if epoch == config["epochs"]:
            atomic_save(directory / "final.pt", checkpoint)
        legacy.write_csv(directory / "epoch_metrics.csv", history)
        write_json(status_path, dict(status="running", arm=arm, completed_epoch=epoch, total_epochs=config["epochs"],
            best_epoch=best_epoch, best_accuracy=best_correct / len(val_rows), last_epoch=record, updated_at=now()))
        print(f"{arm} epoch={epoch}/{config['epochs']} val_acc={metrics['accuracy']:.4f} "
              f"train_acc={train_metrics['accuracy']:.4f} aux={record['auxiliary_loss']:.5f} "
              f"geometry={record['geometry_strength']:.2f} seconds={record['duration_seconds']:.1f}", flush=True)

    del model, optimizer, scheduler, scaler
    gc.collect(); torch.cuda.empty_cache()
    formal = {}
    for kind in ("best", "final"):
        loaded, saved = load_checkpoint(directory / f"{kind}.pt", device=device)
        metric, predictions = legacy.evaluate_model(loaded, val_loader, device, weights, True)
        if metric["correct"] != saved["metrics"]["correct"]:
            raise RuntimeError("Strict reloaded classification differs from saved checkpoint")
        metric.update(checkpoint_epoch=saved["epoch"], checkpoint_sha256=sha(directory / f"{kind}.pt"), strict_reload=True, arm=arm)
        formal[kind] = metric
        write_json(directory / f"{kind}_metrics.json", metric)
        legacy.write_csv(directory / f"{kind}_predictions.csv", predictions)
        del loaded; gc.collect(); torch.cuda.empty_cache()
    result = dict(status="completed", arm=arm, completed_epoch=config["epochs"], best_epoch=best_epoch,
        total_amp_retries=amp_retries, final_checkpoint_sha256=formal["final"]["checkpoint_sha256"],
        best_checkpoint_sha256=formal["best"]["checkpoint_sha256"], best=formal["best"], final=formal["final"], completed_at=now())
    write_json(status_path, result)
    return result


def smoke(device_name="cuda:0"):
    from geometry_model import build_model
    config = configuration()
    configure_runtime(config)
    device = torch.device(device_name)
    rows = read_json(ROOT / "checks" / "smoke_inputs.json") if (ROOT / "checks" / "smoke_inputs.json").exists() else None
    if rows is None:
        import csv
        with (ROOT / "results" / "input_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
            all_rows = list(csv.DictReader(stream))
        rows = [r for label in (0, 1)
                for r in [item for item in all_rows if item["split"] == "train" and int(item["class_id"]) == label][:4]]
        for row in rows:
            row["class_id"] = int(row["class_id"])
        write_json(ROOT / "checks" / "smoke_inputs.json", rows)
    dataset = legacy.PairedDataset(rows)
    inputs = torch.stack([dataset[i][0] for i in range(len(dataset))])
    targets = torch.tensor([r["class_id"] for r in rows])
    weights = torch.ones(2, device=device)
    records = []
    for arm in config["arms"]:
        configure_runtime(config)
        model = build_model(config["source_checkpoint"], arm, config["seed"], device)
        model.set_geometry_strength(0.0)
        initial_hash = state_sha256(model.state_dict())
        model.eval()
        with torch.inference_mode():
            zero = model.forward_bundle(inputs.to(device), return_maps=True)
        zero_logits = zero["logits"].detach().cpu().tolist()
        model.set_geometry_strength(config["maximum_geometry_strength"] if arm == "geometry" else 0.0)
        model.train()
        del zero
        gc.collect()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        scaler = torch.amp.GradScaler("cuda", enabled=config["amp"] and device.type == "cuda")
        began = time.perf_counter()
        result = step(model, inputs, targets, optimizer, scaler, weights, config, device)
        after_hash = state_sha256(model.state_dict())
        assert after_hash != initial_hash, "No model update"
        assert all(np.isfinite(result[key]) for key in ("ce", "auxiliary", "gradient_norm"))
        record = dict(arm=arm, initial_state_sha256=initial_hash, after_state_sha256=after_hash,
            logits_at_zero_strength=zero_logits, ce=result["ce"], auxiliary=result["auxiliary"],
            auxiliary_terms=result["auxiliary_terms"], retries=result["retries"], gradient_norm=result["gradient_norm"],
            seconds=time.perf_counter() - began, maximum_cuda_allocated=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
        records.append(record)
        del model, optimizer, scaler, result
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    assert records[0]["initial_state_sha256"] == records[1]["initial_state_sha256"], "Unpaired initial state"
    np.testing.assert_allclose(records[0]["logits_at_zero_strength"], records[1]["logits_at_zero_strength"], rtol=0, atol=0)
    assert records[0]["auxiliary"] == 0.0 and records[1]["auxiliary"] > 0.0
    report = dict(status="PASS", at=now(), device=str(device), input_paths=[r["absolute_path"] for r in rows],
        input_sha256=[r["sha256"] for r in rows], records=records, source_sha256=current_sources())
    write_json(ROOT / "checks" / "smoke.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def pipeline():
    config = configuration()
    status_path = ROOT / "results" / "pipeline_status.json"
    with run_lock():
        write_json(ROOT / "process.json", dict(status="running", pid=os.getpid(), started_at=now(),
            executable=sys.executable, command=sys.argv, root=str(ROOT)))
        try:
            binding, rows = verify_binding(check_data=True)
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; do not silently change experiment configuration")
            for arm in config["arms"]:
                write_json(status_path, dict(status="training", arm=arm, updated_at=now()))
                train_arm(arm, rows, binding)
            # The auxiliary/extra tensors start identically, and augmentation/order must stay paired.
            dirs = [ROOT / "results" / "training" / arm for arm in config["arms"]]
            initial = [read_json(d / "initialization.json")["initial_state_sha256"] for d in dirs]
            if len(set(initial)) != 1:
                raise RuntimeError("Initial states do not match across arms")
            import csv
            histories = []
            for d in dirs:
                with (d / "epoch_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
                    histories.append(list(csv.DictReader(stream)))
            if any(len(history) != config["epochs"] or [int(row["epoch"]) for row in history] != list(range(1, config["epochs"] + 1))
                   for history in histories):
                raise RuntimeError("Paired training histories do not cover every configured epoch")
            for left, right in zip(*histories):
                for key in ("epoch", "train_samples", "val_samples", "sample_order_sha256", "augmentation_schedule_sha256", "used_lr"):
                    if left[key] != right[key]:
                        raise RuntimeError(f"Paired training contract differs: {key}")
            write_json(ROOT / "checks" / "paired_training.json", dict(status="PASS", epochs=config["epochs"], initialization_sha256=initial[0]))
            write_json(status_path, dict(status="evaluating", updated_at=now()))
            from evaluate_geometry import evaluate_run
            evaluate_run(ROOT, device=config["device"])
            from report_geometry import report
            report(ROOT)
            verify_binding(check_data=True)
            write_json(status_path, dict(status="computations_complete_pending_visual_review", completed_at=now(),
                train_runs=2, epochs_per_arm=config["epochs"], requires_actual_visual_qa=True))
            process = read_json(ROOT / "process.json")
            process.update(status="computations_complete_pending_visual_review", completed_at=now())
            write_json(ROOT / "process.json", process)
        except BaseException as error:
            failure = dict(status="paused" if isinstance(error, InterruptedError) else "failed", at=now(),
                exception_type=type(error).__name__, error=str(error), traceback=traceback.format_exc(), pid=os.getpid())
            write_json(ROOT / "results" / "failure.json", failure)
            write_json(status_path, failure)
            process = read_json(ROOT / "process.json"); process.update(failure)
            write_json(ROOT / "process.json", process)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.preflight or args.freeze:
        preflight(freeze=args.freeze)
    elif args.smoke:
        smoke(args.device)
    else:
        pipeline()


if __name__ == "__main__":
    main()
