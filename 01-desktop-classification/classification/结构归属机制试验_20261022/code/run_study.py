"""Frozen, final-only A/B/C ideal-primitive study. No automatic resume/replay.

--verify is read-only. --run is the sole optimiser execution entry point.
The per-update durable begin/commit ledger conservatively records interrupted
steps whose execution cannot be established. Such runs may not be replayed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
import numpy as np
import torch

from data import build_dataset
from model import GroupingTransformer, compute_losses

ROOT = Path(__file__).resolve().parents[1]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def state_sha256(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode("utf-8"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(str(a.shape).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def configure_determinism(seed, device="cpu"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)


def verify_binding(binding_path=None):
    path = Path(binding_path) if binding_path else ROOT / "results" / "binding.json"
    binding = json.loads(path.read_text(encoding="utf-8"))
    files = binding.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("binding.files must be a nonempty relative-path -> SHA256 dictionary")
    required = {"protocol.json", "code/model.py", "code/run_study.py", "code/data.py", "data/manifest.json"}
    normalized = {str(k).replace("\\", "/"): v for k, v in files.items()}
    if not required.issubset(normalized):
        raise ValueError(f"Unbound required files: {sorted(required - normalized.keys())}")
    root = ROOT.resolve()
    for relative, expected in normalized.items():
        p = (root / relative).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            raise ValueError(f"Invalid bound path: {relative}")
        if sha256(p) != expected:
            raise RuntimeError(f"Frozen binding mismatch: {relative}")
    if binding.get("protocol_sha256") != sha256(ROOT / "protocol.json"):
        raise RuntimeError("protocol_sha256 mismatch or missing")
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    for relative, digest in manifest["files"].items():
        if normalized.get(str(relative).replace("\\", "/")) != digest:
            raise RuntimeError(f"Data file absent from source binding: {relative}")
    return {"binding_sha256": sha256(path), "protocol_sha256": binding["protocol_sha256"],
            "bound_files": len(files), "binding_path": str(path)}


def validate_dataset(dataset):
    expected = {"train", "val", "test", "test_split", "test_appearance", "test_long"}
    if set(dataset) != expected:
        raise ValueError(f"Expected exactly the six frozen splits, received {set(dataset)}")
    for name, d in dataset.items():
        x, valid = d["x"], d["valid"]
        if x.ndim != 4 or x.shape[1] != 2 or x.shape[-1] != 25:
            raise ValueError(f"{name}: bad x shape")
        if valid.dtype != torch.bool or valid.shape != x.shape[:-1]:
            raise ValueError(f"{name}: bad valid")
        for key in ("target", "weight", "main_id"):
            if d[key].shape != valid.shape:
                raise ValueError(f"{name}: bad {key} shape")
        if d["cls"].shape != x.shape[:2]:
            raise ValueError(f"{name}: bad cls shape")
        for key in ("x", "weight", "target", "cls"):
            if not torch.isfinite(d[key]).all():
                raise ValueError(f"{name}: nonfinite {key}")
        if not bool(torch.all(d["weight"][valid] > 0)):
            raise ValueError(f"{name}: nonpositive valid arclength")
        if not bool(torch.all((d["target"] == 0) | (d["target"] == 1))):
            raise ValueError(f"{name}: nonbinary membership target")
        if not bool(torch.all((d["cls"] == 0) | (d["cls"] == 1))):
            raise ValueError(f"{name}: nonbinary class target")
        terminal = valid & (x[..., 24] > 0.5)
        if not bool(torch.all(terminal.sum(-1) == 1)):
            raise ValueError(f"{name}: terminal count")
        if not torch.equal((d["target"] * terminal).sum(-1), d["cls"]):
            raise ValueError(f"{name}: terminal membership/class disagreement")
        if name == "train":
            for fam in range(len(x)):
                ids = []
                targets = []
                for view in (0, 1):
                    sel = valid[fam, view] & (d["main_id"][fam, view] >= 0)
                    a = d["main_id"][fam, view, sel]
                    if len(torch.unique(a)) != len(a):
                        raise ValueError("Training main IDs must be unique per view")
                    order = torch.argsort(a)
                    ids.append(a[order])
                    targets.append(d["target"][fam, view, sel][order])
                if not torch.equal(ids[0], ids[1]):
                    raise ValueError("Training paired main ID sets differ")
                changed = targets[0] != targets[1]
                if not bool(changed.any() and (~changed).any()):
                    raise ValueError("Each train family needs changed and stable main nodes")


def make_order(n_families, steps, batch_families, seed):
    if n_families < batch_families:
        raise ValueError("Not enough training families")
    rng = np.random.default_rng(seed)
    # Same per-seed independent permutation prefixes, reused by all three arms.
    return np.stack([rng.permutation(n_families)[:batch_families]
                     for _ in range(steps)]).astype(np.int64)


def _ratio(n, d):
    return float(n / d) if d else None


def compute_metrics(member_prob, class_logits, data):
    valid = data["valid"].numpy()
    target = data["target"].numpy() > 0.5
    weight = data["weight"].numpy().astype(np.float64) * valid
    pred = member_prob >= 0.5
    tp = weight[pred & target].sum()
    fp = weight[pred & ~target].sum()
    fn = weight[~pred & target].sum()
    changed_rate, stable_rate = [], []
    ids_all = data["main_id"].numpy()
    for family in range(len(valid)):
        views = []
        for view in (0, 1):
            values = {}
            for identifier in np.unique(ids_all[family, view][valid[family, view]]):
                if identifier < 0:
                    continue
                sel = valid[family, view] & (ids_all[family, view] == identifier)
                labels = target[family, view, sel]
                if not np.all(labels == labels[0]):
                    raise ValueError("One physical main ID has inconsistent split targets")
                p = np.average(member_prob[family, view, sel], weights=weight[family, view, sel])
                values[int(identifier)] = (float(p) >= 0.5, bool(labels[0]))
            views.append(values)
        if set(views[0]) != set(views[1]):
            raise ValueError("Paired evaluation main ID sets differ")
        changed, stable = [], []
        for identifier in views[0]:
            (p0, t0), (p1, t1) = views[0][identifier], views[1][identifier]
            if t0 != t1:
                changed.append(float(p0 == t0 and p1 == t1))
            else:
                stable.append(float(p0 != p1))
        if changed:
            changed_rate.append(float(np.mean(changed)))
        if stable:
            stable_rate.append(float(np.mean(stable)))
    return {
        "families": len(valid), "views": int(valid.shape[0] * valid.shape[1]),
        "valid_nodes": int(valid.sum()), "weighted_tp": float(tp),
        "weighted_fp": float(fp), "weighted_fn": float(fn),
        "membership_precision": _ratio(tp, tp + fp), "membership_recall": _ratio(tp, tp + fn),
        "membership_f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "membership_iou": _ratio(tp, tp + fp + fn),
        "class_accuracy": float(np.mean((class_logits >= 0) == data["cls"].numpy().astype(bool))),
        "changed_main_joint_accuracy": float(np.mean(changed_rate)) if changed_rate else None,
        "stable_main_disagreement": float(np.mean(stable_rate)) if stable_rate else None,
        "main_probability_aggregation": "within-view physical main_id arclength-weighted mean before threshold",
    }


@torch.no_grad()
def evaluate(model, dataset, device, batch_families=16):
    model.eval()
    arrays, metrics = {}, {}
    for name, data in dataset.items():
        members, classes = [], []
        for start in range(0, len(data["x"]), batch_families):
            out = model(data["x"][start:start + batch_families].to(device),
                        data["valid"][start:start + batch_families].to(device))
            members.append(out["member_logits"].cpu())
            classes.append(out["class_logits"].cpu())
        member_logits, class_logits = torch.cat(members), torch.cat(classes)
        if not torch.isfinite(member_logits).all() or not torch.isfinite(class_logits).all():
            raise RuntimeError(f"Nonfinite evaluation prediction: {name}")
        probability = member_logits.sigmoid().numpy()
        arrays[name + "__member_logits"] = member_logits.numpy()
        arrays[name + "__member_prob"] = probability
        arrays[name + "__class_logits"] = class_logits.numpy()
        metrics[name] = compute_metrics(probability, class_logits.numpy(), data)
    return arrays, metrics


def check_resources(protocol):
    cfg = protocol["resources"]
    free = shutil.disk_usage(ROOT).free
    used = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    if free < cfg["minimum_free_bytes"] or used > cfg["new_root_bytes_budget"]:
        raise RuntimeError(f"Resource boundary: free={free}, root_bytes={used}")
    return {"disk_free_bytes": free, "new_root_bytes": used}


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def append_event(handle, event):
    handle.write(json.dumps(event, allow_nan=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def run_study(protocol, dataset, binding, device):
    cfg = protocol["train"]
    if (cfg["steps"], cfg["batch_families"], cfg["seeds"], cfg["arms"], cfg["max_executed_updates"]) != (
        1000, 16, [26, 42, 2026], ["A", "B", "C"], 9000,
    ):
        raise ValueError("The bounded study requires the frozen 9 x 1000 update schedule")
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    runs = results / "runs"
    if runs.exists() and any(runs.iterdir()):
        raise RuntimeError("Existing runs found: no automatic resume, overwrite or replay is permitted")
    ledger_path = results / "execution_events.jsonl"
    if ledger_path.exists():
        raise RuntimeError("Existing execution ledger found: manual audit is required")
    lock_path = results / "study_lock.json"
    with lock_path.open("x", encoding="utf-8") as f:
        json.dump({"pid": os.getpid(), "started_utc": utc_now(), "status": "active"}, f)
    begun = committed = 0
    status_path = results / "pipeline_status.json"
    current_status = None
    run_dir = None
    initial_by_seed = {}
    try:
        with ledger_path.open("x", encoding="utf-8", buffering=1) as ledger:
            for seed in cfg["seeds"]:
                order = make_order(len(dataset["train"]["x"]), cfg["steps"], cfg["batch_families"], seed)
                order_dir = results / "orders"
                order_dir.mkdir(exist_ok=True)
                order_path = order_dir / f"seed_{seed}.npy"
                if order_path.exists():
                    raise RuntimeError("Refusing to overwrite order")
                np.save(order_path, order, allow_pickle=False)
                order_digest = sha256(order_path)
                for arm in cfg["arms"]:
                    current_status = None
                    run_dir = None
                    verify_binding(binding["binding_path"])
                    check_resources(protocol)
                    configure_determinism(seed, device)
                    model = GroupingTransformer(protocol["model"]).to(device=device, dtype=torch.float32)
                    initial_digest = state_sha256(model)
                    if seed in initial_by_seed and initial_by_seed[seed] != initial_digest:
                        raise RuntimeError("Paired arms have different initial model states")
                    initial_by_seed[seed] = initial_digest
                    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
                    run_dir = runs / arm / f"seed_{seed}"
                    run_dir.mkdir(parents=True, exist_ok=False)
                    current_status = {"arm": arm, "seed": seed, "pid": os.getpid(), "status": "training",
                                      "executed_steps": 0, "started_steps": 0, "started_utc": utc_now(),
                                      "initial_state_sha256": initial_digest, "order_sha256": order_digest, **binding}
                    atomic_json(run_dir / "run_status.json", current_status)
                    atomic_json(status_path, {"status": "training", "arm": arm, "seed": seed,
                                             "begun_updates": begun, "committed_updates": committed, **binding})
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    model.train()
                    with (run_dir / "loss_history.csv").open("x", encoding="utf-8", newline="") as history:
                        writer = csv.DictWriter(history, fieldnames=["step", "total", "class", "member", "pair", "pair_changed", "pair_stable"])
                        writer.writeheader()
                        for step, indices in enumerate(order, 1):
                            batch = {k: v[indices].to(device) for k, v in dataset["train"].items()}
                            optimizer.zero_grad(set_to_none=True)
                            losses = compute_losses(model(batch["x"], batch["valid"]), batch, arm,
                                                    protocol["loss"]["pair_weight"], protocol["loss"]["pair_margin"])
                            if not bool(torch.isfinite(losses["total"])):
                                raise RuntimeError("Nonfinite loss before update")
                            losses["total"].backward()
                            grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
                            if not bool(torch.isfinite(grads).all()):
                                raise RuntimeError("Nonfinite gradient before update")
                            if begun >= cfg["max_executed_updates"]:
                                raise RuntimeError("Conservative actual-update budget exhausted")
                            append_event(ledger, {"event": "optimizer_step_begin", "arm": arm, "seed": seed,
                                                  "step": step, "utc": utc_now(), "family_indices": indices.tolist()})
                            begun += 1
                            current_status["started_steps"] = step
                            optimizer.step()
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                            append_event(ledger, {"event": "optimizer_step_commit", "arm": arm, "seed": seed,
                                                  "step": step, "utc": utc_now()})
                            committed += 1
                            current_status["executed_steps"] = step
                            row = {k: float(v.detach().cpu()) for k, v in losses.items()}
                            writer.writerow({"step": step, **row})
                            history.flush()
                            if step % 25 == 0 or step == cfg["steps"]:
                                check_resources(protocol)
                                atomic_json(run_dir / "run_status.json", current_status)
                                atomic_json(status_path, {"status": "training", "arm": arm, "seed": seed, "step": step,
                                                         "begun_updates": begun, "committed_updates": committed, **binding})
                                print(json.dumps({"arm": arm, "seed": seed, "step": step, "loss": row["total"]}), flush=True)
                    train_seconds = time.perf_counter() - t0
                    final_digest = state_sha256(model)
                    checkpoint = {"schema": 1, "arm": arm, "seed": seed, "step": cfg["steps"],
                                  "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": capture_rng(),
                                  "initial_state_sha256": initial_digest, "final_state_sha256": final_digest,
                                  "order_sha256": order_digest, "protocol": protocol, "binding": binding}
                    final_path = run_dir / "final1000.pt"
                    tmp = final_path.with_suffix(".pt.tmp")
                    torch.save(checkpoint, tmp)
                    os.replace(tmp, final_path)
                    arrays, metrics = evaluate(model, dataset, device, cfg["batch_families"])
                    prediction_path = run_dir / "test_predictions.npz"
                    np.savez_compressed(prediction_path, **arrays)
                    metadata = {"schema": 1, "splits": list(dataset), "threshold": 0.5,
                                "data_manifest_sha256": sha256(ROOT / "data" / "manifest.json"),
                                "checkpoint_sha256": sha256(final_path), "predictions_sha256": sha256(prediction_path),
                                "initial_state_sha256": initial_digest, "final_state_sha256": final_digest,
                                "order_sha256": order_digest, "train_seconds": train_seconds,
                                "runtime": {"python": sys.version, "torch": torch.__version__,
                                            "numpy": np.__version__, "device": str(device),
                                            "cuda_runtime": torch.version.cuda,
                                            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                                            "argv": sys.argv},
                                "source_data_files": json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))["files"],
                                **binding}
                    atomic_json(run_dir / "prediction_metadata.json", metadata)
                    atomic_json(run_dir / "metrics.json", metrics)
                    verify_binding(binding["binding_path"])
                    current_status.update(status="computations_complete_pending_review", completed_utc=utc_now(),
                                          checkpoint_sha256=metadata["checkpoint_sha256"],
                                          predictions_sha256=metadata["predictions_sha256"], train_seconds=train_seconds)
                    atomic_json(run_dir / "run_status.json", current_status)
                    del optimizer, model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            if begun != 9000 or committed != 9000:
                raise RuntimeError("Study update accounting mismatch")
            atomic_json(status_path, {"status": "computations_complete_pending_review", "begun_updates": begun,
                                     "committed_updates": committed, "completed_utc": utc_now(), **binding})
    except BaseException as error:
        failure = {"status": "failed_no_automatic_replay", "utc": utc_now(), "error": repr(error),
                   "traceback": traceback.format_exc(), "begun_updates": begun, "committed_updates": committed,
                   "unresolved_update_attempts": begun - committed, **binding}
        if current_status is not None and run_dir is not None:
            current_status.update(status="failed_no_automatic_replay", error=repr(error),
                                  unresolved_update_attempts=begun - committed)
            atomic_json(run_dir / "run_status.json", current_status)
        atomic_json(results / "error.json", failure)
        atomic_json(status_path, failure)
        raise
    finally:
        atomic_json(lock_path, {"pid": os.getpid(), "status": "released", "ended_utc": utc_now(),
                                "begun_updates": begun, "committed_updates": committed})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--binding", type=Path, default=ROOT / "results" / "binding.json")
    args = parser.parse_args()
    binding = verify_binding(args.binding)
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    dataset = build_dataset(protocol)
    validate_dataset(dataset)
    if not args.run:
        print(json.dumps({"status": "verify_pass", "splits": list(dataset), **binding}, indent=2))
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    run_study(protocol, dataset, binding, device)


if __name__ == "__main__":
    main()
