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
from sample_order import PairedBatchSampler
from model_adapter import loss_from_outputs


def atomic_checkpoint(path, state):
    temp = path.with_name(path.name + ".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def check_resources(start, config):
    if time.monotonic() - start > config["wall_hours"] * 3600:
        raise RuntimeError("Declared wall-time budget reached; no automatic restart")
    if shutil.disk_usage(ROOT).free < config["minimum_free_GiB"] * 2**30:
        raise RuntimeError("Free space below declared minimum")
    new_bytes = sum(p.stat().st_size for folder in (ROOT / "results", ROOT / "logs")
                    for p in folder.rglob("*") if p.is_file())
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


@torch.no_grad()
def export_maps(model, tag, checkpoint_sha):
    model.eval()
    rows = read_csv(ROOT / "data/localization_inputs.csv")
    out = ROOT / "results" / ("maps_" + tag)
    out.mkdir(exist_ok=False)
    predictions = []
    for row in rows:
        assert sha(row["image_path"]) == row["image_sha256"]
        x, _, _ = ManifestDataset([row])[0]
        logits, maps, _ = four_maps(model, x.unsqueeze(0).cuda(), class_index=1)
        with Image.open(row["image_path"]) as image:
            original = image.convert("RGB")
        arrays = {k: v[0, 0].cpu().numpy() for k, v in maps.items()}
        np.savez_compressed(out / (row["source_id"] + ".npz"), **arrays)
        case = {"source_id": row["source_id"], "image_path": row["image_path"],
                "image_sha256": row["image_sha256"], "checkpoint_sha256": checkpoint_sha,
                "map_class_index": 1, "width": original.width, "height": original.height,
                "logits": logits[0].cpu().tolist(), "maps": {}}
        panels = Image.new("RGB", ((len(arrays)+1) * 300, 325), "white")
        draw = ImageDraw.Draw(panels)
        base = original.resize((300, 300))
        panels.paste(base, (0, 25))
        draw.text((5, 5), row["source_id"] + " original", fill="black")
        for col, (name, array) in enumerate(arrays.items(), 1):
            normalized, boxes = normalize_resize_and_boxes(array, original.width, original.height)
            case["maps"][name] = {"boxes_xyxy": boxes, "threshold": 0.2,
                                  "min_area": 1, "coordinate_convention": "original_image_xyxy_right_bottom_exclusive"}
            rgb = np.array(original).astype(np.float32)
            overlay = rgb.copy()
            overlay[:, :, 0] = 0.65 * rgb[:, :, 0] + 0.35 * normalized * 255
            overlay[:, :, 1:] *= 0.8
            view = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
            painter = ImageDraw.Draw(view)
            for box in boxes:
                painter.rectangle(box["xyxy"], outline="lime", width=2)
            panels.paste(view.resize((300, 300)), (col * 300, 25))
            draw.text((col * 300 + 4, 5), name, fill="black")
        panel_file = out / (row["source_id"] + ".jpg")
        panels.save(panel_file, quality=92)
        case["panel"] = str(panel_file.relative_to(ROOT)).replace("\\", "/")
        predictions.append(case)
    write_json(out / "predictions.json", predictions)
    return len(predictions)


def main():
    config = read_json(ROOT / "protocol.json")
    preflight = read_json(ROOT / "review/gpu_preflight.json")
    assert preflight["status"] == "PASS"
    if (ROOT / "review/run_start.json").exists():
        raise RuntimeError("Run already started; no implicit restart or resume")
    # Exclusive creation prevents two worker launches from racing.
    lock = ROOT / "review/train.lock"
    with lock.open("x", encoding="utf-8") as f:
        f.write(json.dumps({"pid": os.getpid(), "time": now()}))
    binding = verify_binding()
    start = read_json(ROOT / "review/gpu_preflight_start.json")["monotonic"]
    assert time.monotonic() >= start
    check_resources(start, config)
    torch.set_num_threads(4)
    seed_all(26)
    train_rows = read_csv(ROOT / "data/train_5475.csv")
    val_rows = read_csv(ROOT / "data/validation_edited603.csv")
    assert (len(train_rows), len(val_rows)) == (5475, 603)
    train_loader = torch.utils.data.DataLoader(ManifestDataset(train_rows, True), batch_sampler=PairedBatchSampler(),
                                              num_workers=0, pin_memory=False)
    val_loader = torch.utils.data.DataLoader(ManifestDataset(val_rows), batch_size=8,
                                            shuffle=False, num_workers=0, drop_last=False)
    model = build_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    scaler = torch.amp.GradScaler("cuda")
    counts = np.bincount([int(r["class_label"]) for r in train_rows], minlength=2)
    weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device="cuda")
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    checkpoints = ROOT / "results/checkpoints"
    checkpoints.mkdir(exist_ok=False)
    atomic_checkpoint(checkpoints / "initial.pt", {"model": model.state_dict(), "seed": 26,
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        "epoch_completed": 0, "actual_optimizer_updates": 0, "attempts": 0, "AMP_skips": 0,
        "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(),
        "protocol_sha256": sha(ROOT / "protocol.json")})
    protocol_sha = sha(ROOT / "protocol.json")
    write_json(ROOT / "review/run_start.json", {"time": now(), "pid": os.getpid(),
               "binding_sha256": sha(ROOT / "review/freeze.json"), "protocol_sha256": protocol_sha,
               "initial_sha256": sha(checkpoints / "initial.pt"), "fresh_initialization": True,
               "historical_checkpoint_used_for_training": False, "train": 5475, "validation": 603})
    event("run_start", pid=os.getpid(), training_images=5475, validation_images=603)
    print("FORMAL_TRAINING_STARTED BCAM fresh_seed26 epochs100 batch8", flush=True)
    best_acc, best_epoch, updates, attempts, skips = -1.0, 0, 0, 0, 0
    curve_file = ROOT / "results/learning_curve.csv"
    with curve_file.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "attempts", "actual_optimizer_updates", "AMP_skips", "learning_rate_used",
                         "train_legacy_weighted_CE", "train_augmented_accuracy", "validation_CE", "validation_accuracy",
                         "validation_global_weighted_CE", "epoch_seconds", "train_stagger_objective"])
    for epoch in range(1, 101):
        check_resources(start, config)
        begin = time.monotonic()
        model.train()
        train_ce, train_objective, train_correct, train_total = 0.0, 0.0, 0, 0
        lr_used = optimizer.param_groups[0]["lr"]
        for batch, (x, y, ids) in enumerate(train_loader, 1):
            attempts += 1
            if batch % 32 == 1:
                check_resources(start, config)
            event("batch_start", epoch=epoch, batch=batch, attempt=attempts, source_ids=list(ids))
            x, y = x.cuda(), y.cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                output_dict = model(x)
                logits = output_dict["logits"]
                loss, loss_parts = loss_from_outputs(output_dict, y, weights)
                classification_ce = loss_parts["loss_ff"]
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
                  actual_optimizer_updates=updates, amp_scale=scaler.get_scale(), loss=loss.item(),
                  classification_CE=classification_ce.item(), loss_components={k:v.item() for k,v in loss_parts.items()})
            if skips > config["maximum_AMP_skips"]:
                raise RuntimeError("AMP skip budget exceeded")
            train_ce += classification_ce.item() * y.numel()
            train_objective += loss.item() * y.numel()
            train_correct += int((logits.argmax(1) == y).sum().item())
            train_total += y.numel()
            if batch == 1 or batch % 100 == 0:
                print(f"epoch={epoch}/100 batch={batch}/684 updates={updates} AMP_skips={skips} loss={loss.item():.6f}", flush=True)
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
                                  val_metrics["global_class_weighted_CE"], elapsed, train_objective/train_total])
            f.flush()
            os.fsync(f.fileno())
        event("epoch_complete", epoch=epoch, attempts=attempts, actual_optimizer_updates=updates, AMP_skips=skips,
              train_CE=train_ce / train_total, train_stagger_objective=train_objective/train_total, train_accuracy=train_correct / train_total,
              validation=val_metrics, best_epoch=best_epoch, seconds=elapsed)
        print(f"EPOCH_COMPLETE {epoch}/100 train_loss={train_ce/train_total:.6f} train_acc={train_correct/train_total:.4f} val_loss={val_metrics['legacy_batch_weighted_CE']:.6f} val_acc={accuracy:.4f} seconds={elapsed:.1f}", flush=True)
    assert attempts == 68400 and updates + skips == attempts
    shutil.copyfile(checkpoints / "last.pt", checkpoints / "final.pt")
    locks = {tag: {"file": str((checkpoints / (tag + ".pt")).relative_to(ROOT)),
                   "sha256": sha(checkpoints / (tag + ".pt"))} for tag in ("best", "final")}
    write_json(ROOT / "review/checkpoint_lock.json", {"time": now(), "checkpoints": locks,
               "best_epoch": best_epoch, "best_selected_by": "validation classification accuracy, earlier tie wins"})
    event("training_complete", attempts=attempts, actual_optimizer_updates=updates, AMP_skips=skips)
    # A non-augmented full-training pass directly measures the intended fitting objective.
    train_eval = torch.utils.data.DataLoader(ManifestDataset(train_rows), batch_size=8, shuffle=False, num_workers=0)
    final_fitting, train_predictions = evaluate(model, train_eval, weights, 100, "training_unaugmented_final", ROOT / "results/final_training_predictions.jsonl")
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
              "epochs": 100, "attempts": attempts, "actual_optimizer_updates": updates, "AMP_skips": skips,
              "best_epoch": best_epoch, "best_validation_accuracy": best_acc,
              "final_validation": val_metrics, "final_unaugmented_training": final_fitting,
              "original_edited_prediction_agreement": sum(p["original_prediction"] == p["edited_prediction"] for p in paired) / 603,
              "method": "BCAM_author_ResNet50_stagger", "maps_per_checkpoint": map_counts, "localization_correctness": "manual_pending",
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
