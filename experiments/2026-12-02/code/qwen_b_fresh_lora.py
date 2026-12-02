"""Train a fresh BF16 Qwen LoRA and box head on fixed DINO Top-1 proposals."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from aurora_qwen.adapters import Instruct, loaded, peft_module, render_request
from aurora_qwen.five_view_experiment import read_frames, select_threshold
from aurora_qwen.text_prompt_experiment import configuration
from aurora_qwen.training import _setup_lora
from fusion_experiment import Policy, read_json, read_jsonl, replay, write_json, write_jsonl
from qwen_candidate_review import BUDGETS, candidate_records, dino_rows, image_scores, measures, request
from strict_date_recheck import paired_stats, split_audit


PRIMARY = "0.05"
RANK = 8
RATES = (2e-5, 3e-4)
WRONG_BOX_WEIGHT = 4.0


def scores(model, processor, cfg, head, frames, rows):
    prepared = [render_request(processor, request(frames, row, None), cfg)[0] for row in rows]
    widths = [item["input_ids"].shape[1] for item in prepared]
    width = max(widths)
    text_names = ("input_ids", "attention_mask")
    vision_names = ("pixel_values", "image_grid_thw")
    if any(set(item) != set(text_names) | set(vision_names) for item in prepared):
        raise ValueError("Unexpected Qwen processor fields")
    inputs = {name: torch.cat([F.pad(item[name], (width - size, 0),
                                     value=processor.tokenizer.pad_token_id if name == "input_ids" else 0)
                              for item, size in zip(prepared, widths, strict=True)]) for name in text_names}
    inputs.update({name: torch.cat([item[name] for item in prepared]) for name in vision_names})
    base = model.get_base_model()
    hidden = base.model(**{name: value.to(base.device) for name, value in inputs.items()},
                        return_dict=True, use_cache=False).last_hidden_state[:, -1].float()
    return head(F.layer_norm(hidden, (hidden.shape[-1],))).squeeze(-1)


def predict(scorer, model, head, raw, batch, name):
    records = list(candidate_records([{**row, "candidates": row["candidates"][:1]} for row in raw]))
    model.eval()
    head.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(records), batch):
            values.extend(scorer(records[start:start + batch]).cpu().tolist())
            if start == 0 or start % 256 == 0 or start + batch >= len(records):
                print(f"{name} {len(values)}/{len(records)}", flush=True)
    return image_scores(raw, records, values)["top1_review"]


def apply_threshold(rows, threshold):
    result = list(replay(rows, Policy(threshold, threshold)))
    for before, after in zip(rows, result, strict=True):
        after["source_rank"] = before["source_rank"]
    return result


def run_epoch(epoch, scorer, model, head, train, optimizer, args, stream):
    model.train()
    head.train()
    order = list(range(len(train)))
    random.Random(42 + epoch).shuffle(order)
    step_size = args.batch * args.accumulation
    steps = math.ceil(len(train) / step_size)
    warmup = min(50, max(1, (steps * args.epochs) // 20))
    losses = []
    started = perf_counter()
    for step, offset in enumerate(range(0, len(train), step_size), 1):
        indices = order[offset:offset + step_size]
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for start in range(0, len(indices), args.batch):
            rows = [train[i] for i in indices[start:start + args.batch]]
            prediction = scorer(rows)
            labels = prediction.new_tensor([row["target"] for row in rows])
            weight = prediction.new_tensor([args.wrong_box_weight if row["group"] == "wrong_box" else 1.0
                                            for row in rows])
            loss = (F.binary_cross_entropy_with_logits(prediction, labels, reduction="none") * weight).sum() / len(indices)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
            loss.backward()
            total += float(loss.detach())
        absolute = (epoch - 1) * steps + step
        progress = min(1.0, max(0.0, (absolute - warmup) / max(1, steps * args.epochs - warmup)))
        factor = absolute / warmup if absolute <= warmup else .1 + .9 * (1 + math.cos(math.pi * progress)) / 2
        for group, rate in zip(optimizer.param_groups, RATES, strict=True):
            group["lr"] = rate * factor
        norm = torch.nn.utils.clip_grad_norm_(
            [p for group in optimizer.param_groups for p in group["params"]], 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(total)
        event = {"epoch": epoch, "step": step, "steps_per_epoch": steps, "absolute_step": absolute,
                 "loss": total, "lr_adapter": RATES[0] * factor, "lr_head": RATES[1] * factor,
                 "grad_norm": float(norm), "records": len(indices), "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20}
        stream.write(json.dumps(event) + "\n")
        if step == 1 or step % 15 == 0 or step == steps:
            stream.flush()
            print(f"Train epoch={epoch}/{args.epochs} step={step}/{steps} loss={total:.5f} "
                  f"loss_avg20={sum(losses[-20:])/len(losses[-20:]):.5f} lr={event['lr_adapter']:.3g} "
                  f"micro={args.batch} accum={args.accumulation} peak_vram={event['peak_vram_mib']:.0f}MiB", flush=True)
    return perf_counter() - started


def save_epoch(path, model, head, optimizer, epoch, elapsed):
    staging = path.with_name(path.name + ".pending")
    staging.mkdir(exist_ok=False)
    model.save_pretrained(staging / "adapter", safe_serialization=True)
    torch.save(head.state_dict(), staging / "head.pt")
    torch.save(optimizer.state_dict(), staging / "optimizer.pt")
    write_json(staging / "complete.json", {"epoch": epoch, "train_seconds": elapsed})
    staging.rename(path)


def restore(path, model, head):
    peft = peft_module()
    peft.set_peft_model_state_dict(model, peft.load_peft_weights(str(path / "adapter"), device="cpu"))
    head.load_state_dict(torch.load(path / "head.pt", map_location="cpu", weights_only=True))


def validate(path, rows):
    write_jsonl(path / "validation-scores.jsonl", rows)
    report = {}
    for budget in BUDGETS:
        threshold = select_threshold(rows, budget)
        report[str(budget)] = {"threshold": threshold, "scores": measures(apply_threshold(rows, threshold))}
    write_json(path / "validation.json", report)
    main = report[PRIMARY]["scores"]
    print(f"{path.name} primary validation hits={main['hits']['0.50']}/{main['positives']} "
          f"negative_boxes={main['false_boxes']}/{main['negatives']}", flush=True)
    return report


def final_evaluation(output, chosen, test, held, previous):
    baseline = {part: dino_rows(raw) for part, raw in held.items()}
    report = {}
    for budget in BUDGETS:
        key = str(budget)
        qwen_th = chosen[key]["threshold"]
        dino_th = select_threshold(baseline["val"], budget)
        methods = {"A_DINO": apply_threshold(baseline["test"], dino_th),
                   "B_fresh_LoRA": apply_threshold(test, qwen_th),
                   "B_previous_head": read_jsonl(previous / f"test-{key}-B_old_head.jsonl")}
        for name, rows in methods.items():
            write_jsonl(output / f"test-{key}-{name}.jsonl", rows)
        report[key] = {"thresholds": {"dino": dino_th, "qwen": qwen_th},
                       "test": {name: measures(rows) for name, rows in methods.items()},
                       "paired_test_fresh_vs_old": paired_stats(methods["B_previous_head"], methods["B_fresh_LoRA"]),
                       "paired_test_fresh_vs_dino": paired_stats(methods["A_DINO"], methods["B_fresh_LoRA"])}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("prior_top1", type=Path)
    parser.add_argument("proposal_pool", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--wrong-box-weight", type=float, default=WRONG_BOX_WEIGHT)
    args = parser.parse_args()
    if args.wrong_box_weight <= 0:
        parser.error("--wrong-box-weight must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    frames = read_frames(args.manifest)
    groups = {part: [row for row in frames.values() if row["split"] == part] for part in ("train", "val", "test")}
    audit = split_audit(groups)
    train_path = args.prior_top1 / "training-top1.jsonl"
    train = read_jsonl(train_path)
    if len({row["frame"] for row in train}) != len(train) or any(
            frames[row["frame"]]["split"] != "train" or row["rank"] != 1 for row in train):
        raise ValueError("Training contains held-out images, duplicates, or non-Top-1 candidates")
    held = {part: read_jsonl(args.proposal_pool / f"{part}-top5.jsonl") for part in ("val", "test")}
    for name, rows in held.items():
        if [row["id"] for row in rows] != [row["id"] for row in groups[name]]:
            raise ValueError("Held-out proposals do not match the date partitions")
    cfg = configuration(args.config)
    inputs = (args.manifest, train_path, args.config, *(args.proposal_pool / f"{p}-top5.jsonl" for p in held))
    setup = {"base_instruct": str(cfg.paths["instruct"]), "fresh_adapter": True, "bf16": True,
             "rank": RANK, "epochs": args.epochs, "micro_batch": args.batch, "accumulation": args.accumulation,
             "lora_lr": RATES[0], "head_lr": RATES[1], "wrong_box_weight": args.wrong_box_weight,
             "training_groups": dict(Counter(row["group"] for row in train)), "split_audit": audit,
             "sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in inputs}}
    setup_path = args.output / "run-setup.json"
    if setup_path.exists() and read_json(setup_path) != setup:
        raise ValueError("Existing run has different inputs or hyperparameters")
    write_json(setup_path, setup)
    print(f"Fresh Qwen LoRA and linear head. Train {len(train)}, val {len(held['val'])}, test {len(held['test'])}", flush=True)
    reports = {}
    with loaded(lambda: Instruct(cfg)) as wrapper:
        model, metadata = _setup_lora(wrapper.model, RANK, embedding=False)
        head = torch.nn.Linear(model.config.text_config.hidden_size, 1, device=model.device)
        optimizer = torch.optim.AdamW([{"params": [p for p in model.parameters() if p.requires_grad], "lr": RATES[0]},
                                       {"params": list(head.parameters()), "lr": RATES[1]}], weight_decay=.01)
        write_json(args.output / "trainable.json", metadata | {"head_parameters": sum(p.numel() for p in head.parameters())})
        scorer = lambda rows: scores(model, wrapper.processor, cfg, head, frames, rows)
        existing = False
        with (args.output / "training-loss.jsonl").open("a", encoding="utf-8") as stream:
            for epoch in range(1, args.epochs + 1):
                folder = args.output / f"epoch-{epoch:02d}"
                if (folder / "complete.json").exists():
                    if not (folder / "validation.json").exists():
                        restore(folder, model, head)
                        validate(folder, predict(scorer, model, head, held["val"], args.batch, f"Validation epoch={epoch}"))
                    reports[epoch] = read_json(folder / "validation.json")
                    existing = True
                    continue
                if existing:
                    previous = args.output / f"epoch-{epoch - 1:02d}"
                    restore(previous, model, head)
                    optimizer.load_state_dict(torch.load(previous / "optimizer.pt", map_location="cpu", weights_only=True))
                    existing = False
                elapsed = run_epoch(epoch, scorer, model, head, train, optimizer, args, stream)
                save_epoch(folder, model, head, optimizer, epoch, elapsed)
                reports[epoch] = validate(folder, predict(scorer, model, head, held["val"], args.batch, f"Validation epoch={epoch}"))
        best = max(reports, key=lambda e: (reports[e][PRIMARY]["scores"]["hits"]["0.50"],
                                           -reports[e][PRIMARY]["scores"]["false_boxes"], -e))
        write_json(args.output / "selected-epoch.json", {"epoch": best, "validation_budget": PRIMARY,
                                                        "selected_before_test": True, "metrics": reports[best]})
        print(f"Epoch {best} selected from validation. Starting the final test.", flush=True)
        restore(args.output / f"epoch-{best:02d}", model, head)
        test = predict(scorer, model, head, held["test"], args.batch, "Final test")
        final = final_evaluation(args.output, reports[best], test, held, args.prior_top1)
    write_json(args.output / "fresh_lora_summary.json", {"selected_epoch": best, "epochs": reports,
                                                        "test_results": final, "gpu": torch.cuda.get_device_name(),
                                                        "test_dates_previously_used_for_diagnostics": True})
    print("Fresh Qwen LoRA training and test complete", flush=True)


if __name__ == "__main__":
    main()
