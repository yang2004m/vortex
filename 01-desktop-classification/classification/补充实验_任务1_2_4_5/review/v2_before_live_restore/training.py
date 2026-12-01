"""Resumable paired-seed training on the existing train/val directories.

No re-splitting, deduplication, pretrained download, or automatic early stop.
The data order and augmentation RNG depend on (seed, epoch, path), never on
variant. Microbatches accumulate the exact weighted-CE effective-batch loss.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import json
import os
import platform
import random
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from backbone_variants import (VARIANTS, PROJECT_ROOT, build_variant,
    build_canonical_state, load_variant_checkpoint, parameter_report, state_sha256)

SUPPLEMENT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class TrainConfig:
    data_root: str = str(PROJECT_ROOT / "data" / "Aurora-tscam调整后")
    output_dir: str = r"D:\CodexExperiments\classification\20261014_tasks1245\training"
    variant: str = "spatial_channel"
    seed: int = 26
    epochs: int = 100
    batch_size: int = 8            # effective optimizer batch, including tail
    microbatch_size: int = 8
    device: str = "cuda:0"
    amp: bool = True
    lr: float = 1e-4
    weight_decay: float = 0.05
    num_workers: int = 0
    gradient_checkpointing: bool = False
    resume: bool = True
    deterministic: bool = True


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_save(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(rows[0]) if rows else []
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def scan_existing_split(data_root):
    root = Path(data_root).resolve()
    rows = []
    for split in ("train", "val"):
        split_dir = root / split
        classes = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
        if classes != ["0", "1"]:
            raise ValueError(f"Expected existing {split}/0 and {split}/1, found {classes}")
        for class_name in classes:
            paths = sorted((p for p in (split_dir / class_name).rglob("*")
                            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                           key=lambda p: p.relative_to(root).as_posix())
            if not paths:
                raise ValueError(f"Empty class {split}/{class_name}")
            for path in paths:
                rows.append(dict(split=split, class_id=int(class_name),
                    relative_path=path.relative_to(root).as_posix(), absolute_path=str(path),
                    size_bytes=path.stat().st_size, sha256=file_sha256(path)))
    return rows


def input_digest(rows):
    serialized = [{k: row[k] for k in ("split", "class_id", "relative_path", "size_bytes", "sha256")}
                  for row in rows]
    return hashlib.sha256(json.dumps(serialized, sort_keys=True).encode()).hexdigest()


def source_hashes():
    paths = [Path(__file__).resolve(), Path(__file__).with_name("backbone_variants.py"),
             Path(__file__).with_name("training_checks.py"),
             PROJECT_ROOT / "VIT" / "models" / "Deit.py",
             PROJECT_ROOT / "VIT" / "models" / "VIT.py"]
    return {str(path): file_sha256(path) for path in paths if path.exists()}


def require_training_preflight():
    """Every training entry point requires passing gates for this exact code."""
    path = SUPPLEMENT_ROOT / "checks" / "training_checks.json"
    if not path.exists():
        raise RuntimeError(f"Training preflight is missing; run training_checks.py --output {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("passed") is not True or report.get("source_hashes") != source_hashes():
        raise RuntimeError("Training preflight is failed or stale; rerun training_checks.py before training")
    return report


def _derived_seed(seed, epoch, path):
    return int.from_bytes(hashlib.sha256(f"{seed}|{epoch}|{path}".encode()).digest()[:8], "big") % (2 ** 63)


@contextlib.contextmanager
def isolated_cpu_rng(seed):
    # CPU transforms must not reseed the CUDA model's stochastic operations.
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(seed)
            np.random.seed(seed % (2 ** 32))
            torch.random.default_generator.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def build_transforms(train=False):
    operations = [transforms.Resize((440, 440), interpolation=InterpolationMode.BILINEAR),
                  transforms.Grayscale(num_output_channels=1)]
    if train:
        operations.extend([transforms.RandomHorizontalFlip(0.5),
                           transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)])
    operations.extend([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
    return transforms.Compose(operations)


class PairedDataset(Dataset):
    def __init__(self, rows, train=False, seed=26):
        self.rows = sorted(rows, key=lambda row: row["relative_path"])
        self.train, self.seed, self.epoch = train, int(seed), 1
        self.transform = build_transforms(train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["absolute_path"]) as stream:
            image = stream.convert("RGB")
        if self.train:
            with isolated_cpu_rng(_derived_seed(self.seed, self.epoch, row["relative_path"])):
                tensor = self.transform(image)
        else:
            tensor = self.transform(image)
        return tensor, row["class_id"], row["relative_path"], row["sha256"]


def epoch_order(count, seed, epoch):
    order = list(range(count))
    random.Random(_derived_seed(seed, epoch, "__order__")).shuffle(order)
    return order


def metrics_from_predictions(truth, prediction, positive_probability=None):
    truth, prediction = np.asarray(truth, dtype=int), np.asarray(prediction, dtype=int)
    matrix = np.zeros((2, 2), dtype=np.int64)
    np.add.at(matrix, (truth, prediction), 1)
    precision, recall, f1 = [], [], []
    for label in (0, 1):
        tp = int(matrix[label, label])
        p = tp / max(int(matrix[:, label].sum()), 1)
        r = tp / max(int(matrix[label, :].sum()), 1)
        precision.append(p); recall.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    result = dict(samples=len(truth), correct=int((truth == prediction).sum()),
        accuracy=float((truth == prediction).mean()), precision=precision[1], recall=recall[1],
        f1=f1[1], macro_f1=float(np.mean(f1)), balanced_accuracy=float(np.mean(recall)),
        confusion_matrix=matrix.tolist())
    if positive_probability is not None and len(np.unique(truth)) == 2:
        from sklearn.metrics import roc_auc_score
        result["roc_auc"] = float(roc_auc_score(truth, positive_probability))
    return result


def _finite_gradients(model):
    flags = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
    return bool(torch.stack(flags).all().item()) if flags else True


def weighted_microbatch_step(model, inputs, targets, optimizer, scaler, weights,
                             microbatch_size, device, amp):
    """One optimizer step; denominator is the full effective batch's weights."""
    inputs, targets = inputs.to(device), targets.to(device)
    denominator = weights[targets].sum()
    retries = 0
    while True:
        optimizer.zero_grad(set_to_none=True)
        logit_parts, numerator_total = [], 0.0
        for start in range(0, len(targets), microbatch_size):
            xx, yy = inputs[start:start + microbatch_size], targets[start:start + microbatch_size]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model.forward_logits(xx)
                numerator = F.cross_entropy(logits, yy, weight=weights, reduction="sum")
                loss = numerator / denominator
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss).backward()
            numerator_total += float(numerator.detach().double().item())
            logit_parts.append(logits.detach())
        scaler.unscale_(optimizer)
        finite = _finite_gradients(model)
        if finite:
            scaler.step(optimizer)
            scaler.update()
            return (torch.cat(logit_parts), numerator_total, float(denominator.item()), retries)
        if not amp or retries >= 8:
            raise FloatingPointError("Non-finite gradients after AMP retries")
        # GradScaler records found_inf while unscaling; no parameters change.
        scaler.step(optimizer)
        scaler.update()
        retries += 1


@torch.inference_mode()
def evaluate_model(model, loader, device, weights, collect_predictions=True):
    model.eval()
    truth, predictions, positive, rows = [], [], [], []
    numerator_total, denominator_total = 0.0, 0.0
    for inputs, targets, paths, hashes in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model.forward_logits(inputs)
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("Non-finite validation logits")
        numerator_total += float(F.cross_entropy(logits, targets, weight=weights, reduction="sum").item())
        denominator_total += float(weights[targets].sum().item())
        probabilities = logits.softmax(dim=1).cpu().tolist()
        predicted = logits.argmax(dim=1).cpu().tolist()
        target_values, logit_values = targets.cpu().tolist(), logits.cpu().tolist()
        truth.extend(target_values); predictions.extend(predicted)
        positive.extend(p[1] for p in probabilities)
        if collect_predictions:
            for i, path in enumerate(paths):
                rows.append(dict(relative_path=path, sha256=hashes[i], true_id=target_values[i],
                    predicted_id=predicted[i], probability_0=probabilities[i][0], probability_1=probabilities[i][1],
                    logit_0=logit_values[i][0], logit_1=logit_values[i][1]))
    metrics = metrics_from_predictions(truth, predictions, positive)
    metrics["loss"] = numerator_total / denominator_total
    return metrics, rows


def _rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.random.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _restore_rng(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["cpu"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _log(directory, message):
    print(message, flush=True)
    with (directory / "training.log").open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def _write_formal_artifacts(directory, kind, metrics, rows):
    atomic_json(directory / f"{kind}_metrics.json", metrics)
    write_csv(directory / f"{kind}_predictions.csv", rows)
    matrix = metrics["confusion_matrix"]
    write_csv(directory / f"{kind}_confusion_matrix.csv", [
        dict(true_id=i, predicted_0=matrix[i][0], predicted_1=matrix[i][1]) for i in (0, 1)])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(matrix, cmap="Blues")
    for i in (0, 1):
        for j in (0, 1):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted class", ylabel="True class",
           title=f"{metrics['variant']} seed {metrics['seed']} ({kind})")
    fig.tight_layout(); fig.savefig(directory / f"{kind}_confusion_matrix.png", dpi=180); plt.close(fig)


def run_training(config, canonical_state=None, prepared_rows=None):
    """Run one arm/seed through every configured epoch, or resume latest.pt."""
    if isinstance(config, dict):
        config = TrainConfig(**config)
    if config.variant not in VARIANTS or config.epochs < 1 or config.batch_size < 1:
        raise ValueError("Invalid variant/epochs/effective batch")
    if not 1 <= config.microbatch_size <= config.batch_size:
        raise ValueError("microbatch_size must be 1..batch_size")
    preflight_report = require_training_preflight()
    output_root = Path(config.output_dir).resolve()
    data_root = Path(config.data_root).resolve()
    if output_root == data_root or data_root in output_root.parents:
        raise ValueError("Training outputs must not be written into the input dataset")
    directory = output_root / config.variant / f"seed_{config.seed:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    latest_path, status_path = directory / "latest.pt", directory / "run_status.json"
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config.deterministic
    torch.use_deterministic_algorithms(config.deterministic)
    amp = bool(config.amp and device.type == "cuda")
    try:
        rows = prepared_rows if prepared_rows is not None else scan_existing_split(config.data_root)
        digest, hashes = input_digest(rows), source_hashes()
        config_record = asdict(config)
        identity = {k: v for k, v in config_record.items() if k != "resume"}
        provenance = dict(data_sha256=digest, source_hashes=hashes, preserved_existing_split=True,
                          no_generalization_claim=True)
        checkpoint = None
        if latest_path.exists():
            if not config.resume:
                raise FileExistsError(f"Existing run requires resume=True: {directory}")
            checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False)
            if checkpoint["identity"] != identity or checkpoint["provenance"] != provenance:
                raise RuntimeError("Resume rejected: input data, code, or training configuration changed")
        elif (directory / "best.pt").exists():
            raise RuntimeError("best.pt exists without latest.pt; use a fresh output directory")
        if checkpoint is not None and status_path.exists():
            previous_status = json.loads(status_path.read_text(encoding="utf-8"))
            expected_artifacts = [directory / f"{kind}{suffix}" for kind in ("best", "final")
                                  for suffix in (".pt", "_metrics.json", "_predictions.csv", "_confusion_matrix.csv")]
            if (previous_status.get("status") == "completed"
                    and previous_status.get("completed_epoch") == config.epochs
                    and all(path.exists() for path in expected_artifacts)):
                _log(directory, f"Already complete: {config.variant} seed={config.seed}")
                return previous_status
        # A rejected continuation must leave the previous manifest/config intact.
        write_csv(directory / "input_manifest.csv", rows)
        atomic_json(directory / "resolved_config.json", config_record)
        import torchvision, timm, PIL
        atomic_json(directory / "environment.json", dict(python=sys.version, platform=platform.platform(),
            torch=torch.__version__, torchvision=torchvision.__version__, timm=timm.__version__,
            pillow=PIL.__version__, numpy=np.__version__, device=str(device), amp_effective=amp,
            cuda_runtime=torch.version.cuda, gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            pythonhashseed=os.environ.get("PYTHONHASHSEED"), deterministic=config.deterministic))
        atomic_json(directory / "provenance.json", provenance)
        atomic_json(directory / "training_preflight.json", preflight_report)
        train_rows, val_rows = ([r for r in rows if r["split"] == split] for split in ("train", "val"))
        counts = np.bincount([r["class_id"] for r in train_rows], minlength=2)
        weights = torch.tensor(len(train_rows) / (2 * counts), dtype=torch.float32, device=device)
        train_ds, val_ds = PairedDataset(train_rows, True, config.seed), PairedDataset(val_rows)
        val_loader = DataLoader(val_ds, batch_size=config.microbatch_size, shuffle=False, num_workers=config.num_workers)
        model = build_variant(config.variant, config.seed, canonical_state).to(device)
        model.gradient_checkpointing = config.gradient_checkpointing
        atomic_json(directory / "parameter_report.json", parameter_report(model))
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        history, best_correct, best_epoch, start_epoch, total_retries = [], -1, 0, 1, 0
        initial_hash = state_sha256(model.state_dict())
        if checkpoint is not None:
            model.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"]); scaler.load_state_dict(checkpoint["scaler"])
            history, best_correct, best_epoch = checkpoint["history"], checkpoint["best_correct"], checkpoint["best_epoch"]
            start_epoch, total_retries = checkpoint["epoch"] + 1, checkpoint["total_amp_retries"]
            initial_hash = checkpoint["initial_state_sha256"]
            _restore_rng(checkpoint["rng"])
            _log(directory, f"Resuming {config.variant} seed={config.seed} at epoch {start_epoch}")
        atomic_json(directory / "initialization.json", dict(seed=config.seed, initial_state_sha256=initial_hash,
            paired_canonical_initialization=True, class_counts=counts.tolist(), class_weights=weights.cpu().tolist()))
        for epoch in range(start_epoch, config.epochs + 1):
            began, used_lr = time.perf_counter(), float(optimizer.param_groups[0]["lr"])
            train_ds.epoch = epoch
            order = epoch_order(len(train_ds), config.seed, epoch)
            loader = DataLoader(train_ds, batch_size=config.batch_size, sampler=order,
                                num_workers=config.num_workers, drop_last=False)
            model.train()
            truth, predicted, order_paths = [], [], []
            numerator_total, denominator_total, epoch_retries = 0.0, 0.0, 0
            for inputs, targets, paths, _hashes in loader:
                logits, numerator, denominator, retries = weighted_microbatch_step(model, inputs, targets,
                    optimizer, scaler, weights, config.microbatch_size, device, amp)
                numerator_total += numerator; denominator_total += denominator
                truth.extend(targets.tolist()); predicted.extend(logits.argmax(1).cpu().tolist())
                order_paths.extend(paths); epoch_retries += retries
            expected_paths = [train_ds.rows[index]["relative_path"] for index in order]
            if order_paths != expected_paths or len(truth) != len(train_ds):
                raise RuntimeError("Training epoch did not cover the frozen ordered sample list")
            train_metrics = metrics_from_predictions(truth, predicted)
            train_metrics["loss"] = numerator_total / denominator_total
            val_metrics, _ = evaluate_model(model, val_loader, device, weights, False)
            improved = val_metrics["correct"] > best_correct
            if improved:
                best_correct, best_epoch = val_metrics["correct"], epoch
            scheduler.step(); total_retries += epoch_retries
            flat = dict(epoch=epoch, used_lr=used_lr, next_lr=float(optimizer.param_groups[0]["lr"]),
                best_so_far=int(improved), best_epoch=best_epoch, amp_retries=epoch_retries,
                total_amp_retries=total_retries, amp_scale=float(scaler.get_scale()),
                duration_seconds=time.perf_counter() - began,
                sample_order_sha256=hashlib.sha256("\n".join(order_paths).encode()).hexdigest(),
                augmentation_schedule_sha256=hashlib.sha256("\n".join(str(_derived_seed(config.seed, epoch, r["relative_path"]))
                    for r in train_ds.rows).encode()).hexdigest())
            for split, values in (("train", train_metrics), ("val", val_metrics)):
                flat.update({f"{split}_{k}": v for k, v in values.items() if k != "confusion_matrix"})
            history.append(flat)
            payload = dict(model=model.state_dict(), variant=config.variant, seed=config.seed, epoch=epoch,
                classes=["0", "1"], class_to_idx={"0": 0, "1": 1},
                config=config_record, metrics=val_metrics, identity=identity, provenance=provenance,
                initial_state_sha256=initial_hash)
            if improved:
                atomic_save(directory / "best.pt", payload)
            resume_payload = dict(payload, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(), rng=_rng_state(), history=history, best_correct=best_correct,
                best_epoch=best_epoch, total_amp_retries=total_retries)
            atomic_save(latest_path, resume_payload)
            write_csv(directory / "epoch_metrics.csv", history)
            atomic_json(status_path, dict(status="running", variant=config.variant, seed=config.seed,
                completed_epoch=epoch, total_epochs=config.epochs, best_epoch=best_epoch,
                best_accuracy=best_correct / len(val_ds)))
            _log(directory, f"{config.variant} seed={config.seed} epoch={epoch:03d}/{config.epochs} "
                 f"train_loss={train_metrics['loss']:.5f} train_acc={train_metrics['accuracy']:.4f} "
                 f"val_loss={val_metrics['loss']:.5f} val_acc={val_metrics['accuracy']:.4f} "
                 f"best_epoch={best_epoch} seconds={flat['duration_seconds']:.1f} amp_retries={epoch_retries}")
        final_metrics, _ = evaluate_model(model, val_loader, device, weights, False)
        atomic_save(directory / "final.pt", dict(model=model.state_dict(), variant=config.variant,
            classes=["0", "1"], class_to_idx={"0": 0, "1": 1},
            seed=config.seed, epoch=config.epochs, config=config_record, metrics=final_metrics,
            identity=identity, provenance=provenance, initial_state_sha256=initial_hash))
        del model, optimizer, scheduler, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        formal = {}
        for kind in ("best", "final"):
            loaded, payload = load_variant_checkpoint(directory / f"{kind}.pt", device)
            metric, predictions = evaluate_model(loaded, val_loader, device, weights, True)
            metric.update(variant=config.variant, seed=config.seed, checkpoint_epoch=payload["epoch"],
                          checkpoint_sha256=file_sha256(directory / f"{kind}.pt"), strict_reload=True)
            _write_formal_artifacts(directory, kind, metric, predictions)
            formal[kind] = metric
            del loaded
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        write_csv(directory / "epoch_metrics.csv", history)
        rows_after = scan_existing_split(config.data_root)
        integrity_after = dict(data_sha256=input_digest(rows_after), source_hashes=source_hashes())
        atomic_json(directory / "integrity_after.json", integrity_after)
        if integrity_after["data_sha256"] != digest or integrity_after["source_hashes"] != hashes:
            raise RuntimeError("Input data or source code changed during training")
        result = dict(variant=config.variant, seed=config.seed, status="completed", best_epoch=best_epoch,
                      completed_epoch=config.epochs, best=formal["best"], final=formal["final"],
                      output_directory=str(directory), total_amp_retries=total_retries)
        atomic_json(status_path, result)
        summarize_completed(output_root)
        return result
    except BaseException as error:
        atomic_json(status_path, dict(status="failed", variant=config.variant, seed=config.seed,
            exception_type=type(error).__name__, error=str(error), traceback=traceback.format_exc()))
        _log(directory, f"FAILED {type(error).__name__}: {error}")
        raise


def summarize_completed(output_root):
    root = Path(output_root)
    summaries, excluded = [], []
    for variant in VARIANTS:
        for kind in ("best", "final"):
            metrics = []
            for path in sorted((root / variant).glob(f"seed_*/{kind}_metrics.json")):
                seed_dir = path.parent
                status_path, config_path = seed_dir / "run_status.json", seed_dir / "resolved_config.json"
                if not status_path.exists() or not config_path.exists():
                    excluded.append(dict(path=str(path), reason="missing completion status or configuration"))
                    continue
                status = json.loads(status_path.read_text(encoding="utf-8"))
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if (status.get("status") != "completed"
                        or status.get("completed_epoch") != config.get("epochs")):
                    excluded.append(dict(path=str(path), reason="run not fully completed and verified"))
                    continue
                metric = json.loads(path.read_text(encoding="utf-8"))
                recorded = status.get(kind, {})
                checkpoint_path = seed_dir / f"{kind}.pt"
                expected_hash = metric.get("checkpoint_sha256")
                if (metric.get("variant") != variant or metric.get("seed") != status.get("seed")
                        or metric != recorded or not checkpoint_path.exists() or not expected_hash
                        or file_sha256(checkpoint_path) != expected_hash):
                    excluded.append(dict(path=str(path), reason="metric/checkpoint does not match completed status"))
                    continue
                metrics.append(metric)
            if not metrics:
                continue
            record = dict(variant=variant, checkpoint_kind=kind, n_seeds=len(metrics),
                          seeds=";".join(str(m["seed"]) for m in metrics))
            for name in ("accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy", "roc_auc", "loss"):
                values = np.asarray([m[name] for m in metrics if name in m], dtype=float)
                if len(values):
                    record[f"{name}_mean"] = float(values.mean())
                    record[f"{name}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
            summaries.append(record)
    atomic_json(root / "aggregate_metrics.json", summaries)
    atomic_json(root / "aggregate_excluded.json", excluded)
    fields = list(dict.fromkeys(key for row in summaries for key in row))
    write_csv(root / "aggregate_metrics.csv", summaries, fields)
    return summaries


def run_suite(config, seeds=(26, 42, 2026), variants=VARIANTS):
    if isinstance(config, dict):
        config = TrainConfig(**config)
    rows = scan_existing_split(config.data_root)
    results = []
    for seed in seeds:
        canonical = build_canonical_state(seed)
        for variant in variants:
            values = asdict(config); values.update(seed=seed, variant=variant)
            results.append(run_training(TrainConfig(**values), canonical_state=canonical, prepared_rows=rows))
        del canonical
        gc.collect()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=TrainConfig.data_root)
    parser.add_argument("--output-dir", default=TrainConfig.output_dir)
    parser.add_argument("--variant", choices=(*VARIANTS, "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[26, 42, 2026])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--microbatch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    values = vars(args).copy(); seeds = values.pop("seeds")
    variant = values.pop("variant")
    run_suite(TrainConfig(**values), seeds, VARIANTS if variant == "all" else (variant,))


if __name__ == "__main__":
    main()
