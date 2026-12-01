"""Fresh PPCAM training. No implicit resume, no localization correctness scores."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from common import ROOT, event, now, read_csv, read_json, seed_all, sha, verify_binding, write_json
from model_adapter import build_model, ManifestDataset, logits_only, four_maps, normalize_resize_and_boxes


def atomic_checkpoint(path, state):
    temp = path.with_name(path.name + ".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def check_resources(start, config):
    if time.monotonic() - start > config["wall_hours"] * 3600:
        raise RuntimeError("Declared wall-time budget reached; no automatic restart")
    if shutil.disk_usage(ROOT).free < config["minimum_free_GiB"] * 2**30:
        raise RuntimeError("Free space below declared minimum")
    new_bytes = sum(p.stat().st_size for p in ROOT.parent.rglob("*") if p.is_file())
    if new_bytes > config["new_results_budget_GiB"] * 2**30:
        raise RuntimeError("New result files exceeded declared space budget")


@torch.no_grad()
def evaluate(model, loader, weights, epoch, role, output_file):
    model.eval()
    total, correct, batch_ce_sum, ce_weighted_sum, weight_sum = 0, 0, 0.0, 0.0, 0.0
    records = []
    for x, y, ids in loader:
        x, y = x.cuda(), y.cuda()
        logits = logits_only(model, x)
        raw_ce = F.cross_entropy(logits, y, reduction="none")
        weighted_ce = raw_ce * weights[y]
        batch_ce = weighted_ce.sum() / weights[y].sum()
        if not torch.isfinite(logits).all() or not torch.isfinite(batch_ce):
            raise RuntimeError("Non-finite validation output")
        predictions = logits.argmax(1)
        correct += int((predictions == y).sum().item())
        total += y.numel()
        batch_ce_sum += batch_ce.item() * y.numel()
        ce_weighted_sum += weighted_ce.sum().item()
        weight_sum += weights[y].sum().item()
        scores = logits.softmax(1).cpu().tolist()
        for i, source_id in enumerate(ids):
            records.append({"epoch": epoch, "role": role, "source_id": source_id,
                            "label": int(y[i].item()), "prediction": int(predictions[i].item()),
                            "logits": logits[i].cpu().tolist(), "probabilities": scores[i],
                            "CE_unweighted": float(raw_ce[i].item())})
    with output_file.open("a", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    result = {"images": total, "accuracy_existing_image_labels": correct / total,
              "correct_image_labels": correct, "legacy_batch_weighted_CE": batch_ce_sum / total,
              "global_class_weighted_CE": ce_weighted_sum / weight_sum}
    return result, records


from readout_export import export_maps


def main():
    resume_begin = time.monotonic()
    if os.environ.get("PPCAM_EXPLICIT_USER_RESUME") != "1":
        raise RuntimeError("Paused: explicit user-requested resume launcher is required")
    config = read_json(ROOT / "protocol.json")
    resume_plan = read_json(ROOT / "resume_plan.json")
    assert sha(Path(resume_plan["checkpoint"])) == resume_plan["checkpoint_sha256"]
    assert sha(ROOT / "protocol.json") == resume_plan["original_protocol_sha256"]
    preflight = read_json(ROOT / "review/gpu_preflight.json")
    assert preflight["status"] == "PASS"
    if (ROOT / "review/run_start.json").exists():
        raise RuntimeError("Run already started; no implicit restart or resume")
    # Exclusive creation prevents two worker launches from racing.
    lock = ROOT / "review/train.lock"
    with lock.open("x", encoding="utf-8") as f:
        f.write(json.dumps({"pid": os.getpid(), "time": now()}))
    binding = verify_binding()
    start = resume_begin - resume_plan["active_elapsed_seconds_used_before_pause"]
    check_resources(start, config)
    torch.set_num_threads(4)
    seed_all(26)
    train_rows = read_csv(ROOT / "data/train_5475.csv")
    val_rows = read_csv(ROOT / "data/validation_edited603.csv")
    assert (len(train_rows), len(val_rows)) == (5475, 603)
    paired_indices = np.load(ROOT / "data/paired_indices_first100.npy")
    class PairedEpochSampler:
        epoch_index = 0
        def __iter__(self):
            return iter(paired_indices[self.epoch_index % 100].tolist())
        def __len__(self):
            return 684
    epoch_sampler = PairedEpochSampler()
    train_loader = torch.utils.data.DataLoader(ManifestDataset(train_rows, True), batch_sampler=epoch_sampler,
                                              num_workers=0, pin_memory=False)
    val_loader = torch.utils.data.DataLoader(ManifestDataset(val_rows), batch_size=8,
                                            shuffle=False, num_workers=0, drop_last=False)
    model = build_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    scaler = torch.amp.GradScaler("cuda")
    counts = np.bincount([int(r["class_label"]) for r in train_rows], minlength=2)
    weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device="cuda")
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    checkpoints = ROOT / "results/checkpoints"
    checkpoints.mkdir(exist_ok=True)
    resume_state = torch.load(Path(resume_plan["checkpoint"]), map_location="cpu", weights_only=False)
    assert resume_state["epoch_completed"] == 39 and resume_state["attempts"] == 26676
    model.load_state_dict(resume_state["model"], strict=True)
    optimizer.load_state_dict(resume_state["optimizer"])
    scheduler.load_state_dict(resume_state["scheduler"])
    scaler.load_state_dict(resume_state["scaler"])
    assert scheduler.state_dict()["T_max"] == 200
    protocol_sha = sha(ROOT / "protocol.json")
    write_json(ROOT / "review/run_start.json", {"time": now(), "pid": os.getpid(),
               "binding_sha256": sha(ROOT / "review/freeze.json"), "protocol_sha256": protocol_sha,
               "initial_sha256": resume_plan["logical_run_initial_sha256"], "fresh_initialization": False, "resumed_from_epoch":39, "resume_checkpoint_sha256":resume_plan["checkpoint_sha256"],
               "historical_checkpoint_used_for_training": False, "train": 5475, "validation": 603})
    event("resume_start", pid=os.getpid(), training_images=5475, validation_images=603, resumed_epoch=39, actual_optimizer_updates=resume_state["actual_optimizer_updates"])
    print("FORMAL_TRAINING_RESUMED from_epoch39 target200 batch8", flush=True)
    best_acc = resume_state["best_validation_accuracy"]
    best_epoch = resume_state["best_epoch"]
    updates = resume_state["actual_optimizer_updates"]
    attempts = resume_state["attempts"]
    skips = resume_state["AMP_skips"]
    curve_file = ROOT / "results/learning_curve.csv"
    assert len(read_csv(curve_file)) == resume_state["epoch_completed"]
    random.setstate(resume_state["rng_python"])
    np.random.set_state(resume_state["rng_numpy"])
    torch.set_rng_state(resume_state["rng_torch"])
    torch.cuda.set_rng_state_all(resume_state["rng_cuda"])
    for epoch in range(resume_state["epoch_completed"] + 1, config["epochs"] + 1):
        check_resources(start, config)
        begin = time.monotonic()
        epoch_sampler.epoch_index = epoch - 1
        model.train()
        train_ce, train_correct, train_total = 0.0, 0, 0
        lr_used = optimizer.param_groups[0]["lr"]
        for batch, (x, y, ids) in enumerate(train_loader, 1):
            attempts += 1
            if batch % 32 == 1:
                check_resources(start, config)
            event("batch_start", epoch=epoch, batch=batch, attempt=attempts, source_ids=list(ids))
            x, y = x.cuda(), y.cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updated = scaler.get_scale() >= old_scale
            if updated:
                updates += 1
            else:
                skips += 1
            # Original script processes each sampled batch once; AMP skips do not replay a batch.
            event("batch_complete", epoch=epoch, batch=batch, attempt=attempts, updated=updated,
                  actual_optimizer_updates=updates, amp_scale=scaler.get_scale(), loss=loss.item())
            if skips > config["maximum_AMP_skips"]:
                raise RuntimeError("AMP skip budget exceeded")
            train_ce += loss.item() * y.numel()
            train_correct += int((logits.argmax(1) == y).sum().item())
            train_total += y.numel()
            if batch == 1 or batch % 100 == 0:
                print(f"epoch={epoch}/200 batch={batch}/684 updates={updates} AMP_skips={skips} loss={loss.item():.6f}", flush=True)
        event("validation_start", epoch=epoch, actual_optimizer_updates=updates)
        val_metrics, val_records = evaluate(model, val_loader, weights, epoch, "validation", ROOT / "results/validation_predictions.jsonl")
        scheduler.step()
        elapsed = time.monotonic() - begin
        accuracy = val_metrics["accuracy_existing_image_labels"]
        improved = accuracy > best_acc
        if improved:
            best_acc, best_epoch = accuracy, epoch
        optimizer.zero_grad(set_to_none=True)
        assert all(torch.isfinite(v).all() for v in model.state_dict().values())
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "epoch_completed": epoch, "best_epoch": best_epoch,
                 "best_validation_accuracy": best_acc, "actual_optimizer_updates": updates, "attempts": attempts,
                 "AMP_skips": skips, "protocol_sha256": protocol_sha, "rng_python": random.getstate(),
                 "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all()}
        atomic_checkpoint(checkpoints / "last.pt", state)
        if improved:
            atomic_checkpoint(checkpoints / "best.pt", state)
        with curve_file.open("a", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow([epoch, attempts, updates, skips, lr_used, train_ce / train_total,
                                  train_correct / train_total, val_metrics["legacy_batch_weighted_CE"], accuracy,
                                  val_metrics["global_class_weighted_CE"], elapsed])
            f.flush()
            os.fsync(f.fileno())
        event("epoch_complete", epoch=epoch, attempts=attempts, actual_optimizer_updates=updates, AMP_skips=skips,
              train_CE=train_ce / train_total, train_accuracy=train_correct / train_total,
              validation=val_metrics, best_epoch=best_epoch, seconds=elapsed)
        print(f"EPOCH_COMPLETE {epoch}/200 train_loss={train_ce/train_total:.6f} train_acc={train_correct/train_total:.4f} val_loss={val_metrics['legacy_batch_weighted_CE']:.6f} val_acc={accuracy:.4f} seconds={elapsed:.1f}", flush=True)
        if epoch == 100:
            milestone_file = checkpoints / "epoch100.pt"
            shutil.copyfile(checkpoints / "last.pt", milestone_file)
            milestone_sha = sha(milestone_file)
            write_json(ROOT / "review/epoch100_lock.json", {"epoch":100,"file":str(milestone_file.relative_to(ROOT)),"sha256":milestone_sha})
            export_maps(model, "epoch100", milestone_sha)
            event("epoch100_localization_export_complete", actual_optimizer_updates=updates)
    assert attempts == 136800 and updates + skips == attempts
    shutil.copyfile(checkpoints / "last.pt", checkpoints / "final.pt")
    locks = {tag: {"file": str((checkpoints / (tag + ".pt")).relative_to(ROOT)),
                   "sha256": sha(checkpoints / (tag + ".pt"))} for tag in ("best", "final")}
    write_json(ROOT / "review/checkpoint_lock.json", {"time": now(), "checkpoints": locks,
               "best_epoch": best_epoch, "best_selected_by": "validation classification accuracy, earlier tie wins"})
    event("training_complete", attempts=attempts, actual_optimizer_updates=updates, AMP_skips=skips)
    # A non-augmented full-training pass directly measures the intended fitting objective.
    train_eval = torch.utils.data.DataLoader(ManifestDataset(train_rows), batch_size=8, shuffle=False, num_workers=0)
    final_fitting, train_predictions = evaluate(model, train_eval, weights, 200, "training_unaugmented_final", ROOT / "results/final_training_predictions.jsonl")
    by_id = {r["source_id"]: r for r in train_predictions}
    paired = [{"source_id": r["source_id"], "original_prediction": by_id[r["source_id"]]["prediction"],
               "edited_prediction": r["prediction"], "original_probability1": by_id[r["source_id"]]["probabilities"][1],
               "edited_probability1": r["probabilities"][1]} for r in val_records]
    write_json(ROOT / "results/original_edited_pairs.json", paired)
    map_counts = {"final": export_maps(model, "final", locks["final"]["sha256"])}
    # This checkpoint was created by this run; NumPy RNG metadata requires a trusted local load.
    best = torch.load(checkpoints / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"], strict=True)
    map_counts["best"] = export_maps(model, "best", locks["best"]["sha256"])
    result = {"status": "TRAINING_AND_EXPORT_COMPLETE_AWAITING_AUDIT", "time": now(),
              "epochs": 200, "attempts": attempts, "actual_optimizer_updates": updates, "AMP_skips": skips,
              "best_epoch": best_epoch, "best_validation_accuracy": best_acc,
              "final_validation": val_metrics, "final_unaugmented_training": final_fitting,
              "original_edited_prediction_agreement": sum(p["original_prediction"] == p["edited_prediction"] for p in paired) / 603,
              "maps_per_checkpoint": map_counts, "localization_correctness": "manual_pending",
              "automatic_localization_F1": False, "independent_validation": False}
    write_json(ROOT / "results/summary.json", result)
    event("worker_complete", actual_optimizer_updates=updates)


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException as error:
        exit_code = 1
        write_json(ROOT / "review/worker_error.json", {"time": now(), "error": repr(error), "traceback": traceback.format_exc()})
        print(traceback.format_exc(), flush=True)
    finally:
        write_json(ROOT / "review/worker_exit.json", {"time": now(), "pid": os.getpid(), "exit_code": exit_code})
    raise SystemExit(exit_code)
