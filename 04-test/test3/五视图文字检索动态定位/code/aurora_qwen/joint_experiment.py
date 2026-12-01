"""Five epoch-block updates with training-only retrieval and held-out inference."""

import argparse
from dataclasses import replace
import gc
from math import ceil
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from .adapters import Dino, Embedder, Instruct, RETRIEVAL_INSTRUCTION, image_with_limit, loaded
from .checkpoints import read_checkpoint
from .config import load_config
from .dataset import _comparison_rows
from .five_view_experiment import (
    DINO_PHRASE, PROMPT, batched_detections, compare_splits, partition_metrics, read_frames, select_threshold,
)
from .geometry import area, five_views, intersection, iou
from .paired_splits import paired_roi_pairs
from .storage import digest, json_dump, json_read, jsonl_dump, jsonl_read, open_rgb, save_npz
from .training import _embedding_lora, _loop, _setup_lora
from .training_options import training_settings


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def phase(root, name, epoch, rows, group, epochs, batch, operation, pilot, *, continuation_lr=None):
    output = root / f"epoch-{epoch:02d}" / name
    if (output / "complete.json").is_file():
        return output
    output.mkdir(parents=True, exist_ok=True)
    previous = root / f"epoch-{epoch-1:02d}" / name
    checkpoints = output / "checkpoints"
    if checkpoints.is_dir() and any(checkpoints.glob("step-*/training_state.pt")):
        checkpoint = read_checkpoint(output)
    else:
        checkpoint = read_checkpoint(previous) if epoch > 1 else None
    if checkpoint is None or checkpoint.progress["next_epoch"] < epoch:
        steps_epoch = ceil(len(rows) / 8)
        args = argparse.Namespace(command=name, out=output, epochs=epoch, seed=42, rank=4, lr=5e-5,
                                  grad_accum=8, micro_batch_size=batch, save_every_epochs=1,
                                  save_every_steps=0, lr_schedule="cosine",
                                  warmup_steps=1 if pilot else min(30, steps_epoch),
                                  min_lr=5e-6)
        if continuation_lr is not None:
            args.lr = args.min_lr = continuation_lr
            args.warmup_steps = 0
            args.lr_schedule = "constant"
        training_settings(args)
        settings = {"phase": name, "group": group, "records": len(rows),
                    "lr_schedule_steps": epochs * steps_epoch, "target_epochs": epochs,
                    "lr_schedule": args.lr_schedule, "lr": args.lr, "micro_batch_size": batch}
        torch.manual_seed(args.seed)
        print(f"{group} epoch {epoch}/{epochs}: {name}, {len(rows)} records", flush=True)
        operation(args, settings, checkpoint)
        cleanup()
        checkpoint = read_checkpoint(output)
    json_dump(output / "complete.json", {"completed_epoch": epoch, "step": checkpoint.progress["step"]})
    return output


def adapter_path(phase_dir):
    return read_checkpoint(phase_dir).directory / "adapter"


def adapted_vectors(embedder, images):
    side = embedder.cfg.models["image_side"]
    batch_size = embedder.cfg.models["embedding_batch_size"]
    values = []
    for start in range(0, len(images), batch_size):
        rows = [{"image": image_with_limit(image, side), "instruction": RETRIEVAL_INSTRUCTION}
                for image in images[start:start + batch_size]]
        values.append(embedder._vectors(rows))
    vectors = np.concatenate(values).astype(np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def retrieval_evidence(cfg, rows, train, adapter, destination, ref_cap):
    if destination.is_file():
        with np.load(destination, allow_pickle=False) as saved:
            return dict(zip(saved["ids"].tolist(), saved["values"], strict=True))
    pools = {(scale, label): [] for scale in ("full", "local") for label in (0, 1)}
    order = train.copy()
    random.Random(42).shuffle(order)
    for row in order:
        image = open_rgb(row["path"])
        global_view, *local_views = five_views(image.size)
        for tile in (global_view, *local_views):
            scale = "full" if tile.id == "full" else "local"
            # A border fragment is not a clean negative window.
            clipped = [intersection(tile.box, box) for box in row["boxes"]]
            if any(0 < pixels < area(box) for pixels, box in zip(clipped, row["boxes"], strict=True)):
                continue
            label = int(any(clipped))
            pool = pools[scale, label]
            if len(pool) < ref_cap and all(ref[0] != row["capture"] for ref in pool):
                pool.append((row["capture"], row["id"], tile.id, image.crop(tile.box)))
        if all(len(pool) == ref_cap for pool in pools.values()):
            break
    if any(len(pool) < 2 for pool in pools.values()):
        raise ValueError(f"Insufficient training references: {[(key, len(pool)) for key, pool in pools.items()]}")
    evidence = {}
    reference_records = [{"scale": scale, "label": label, "capture": item[0], "id": item[1], "view": item[2]}
                         for (scale, label), pool in pools.items() for item in pool]
    with loaded(lambda: Embedder(cfg, adapter)) as model:
        encoded = {key: (adapted_vectors(model, [ref[3] for ref in pool]),
                         np.asarray([ref[0] for ref in pool])) for key, pool in pools.items()}
        for start in range(0, len(rows), 4):
            batch = rows[start:start+4]
            images = [open_rgb(row["path"]) for row in batch]
            views = [image.crop(tile.box) for image in images for tile in five_views(image.size)]
            vectors = adapted_vectors(model, views).reshape(len(batch), 5, -1)
            for row, five in zip(batch, vectors, strict=True):
                values = []
                for index, vector in enumerate(five):
                    for label in (1, 0):
                        refs, capture = encoded["full" if index == 0 else "local", label]
                        allowed = refs[capture != row["capture"]]
                        # Ignore references from other versions of the same observation.
                        values.append(float((allowed @ vector).max()))
                evidence[row["id"]] = np.asarray(values, dtype=np.float32)
            if start == 0 or (start + 4) % 200 == 0:
                print(f"Five-view Embedding features {len(evidence)}/{len(rows)}", flush=True)
    save_npz(destination, ids=list(evidence), values=np.stack(list(evidence.values())))
    jsonl_dump(destination.with_suffix(".references.jsonl"), reference_records)
    print(f"Five-view Embedding features {len(evidence)}/{len(rows)}", flush=True)
    return evidence


def frame_logits(adapter, model, head, rows, evidence):
    processor = adapter.processor
    images = [image_with_limit(open_rgb(row["path"]), adapter.cfg.models["image_side"]) for row in rows]
    template = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
        tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[template] * len(images), images=images, padding=True, return_tensors="pt").to(model.device)
    hidden = model.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
    positions = torch.arange(hidden.shape[1], device=hidden.device)
    last = (inputs.attention_mask * positions).amax(dim=1)
    vectors = hidden[torch.arange(len(rows), device=hidden.device), last].float()
    features = torch.as_tensor(np.stack([evidence[row["id"]] for row in rows]), device=vectors.device)
    return head(torch.cat((F.layer_norm(vectors, (vectors.shape[-1],)), features), dim=1)).flatten()


def train_gate(cfg, args, settings, checkpoint, rows, evidence):
    with loaded(lambda: Instruct(cfg)) as adapter:
        tuned, _ = _setup_lora(adapter.model, args.rank, embedding=False)
        base = tuned.get_base_model()
        head = torch.nn.Linear(base.config.text_config.hidden_size + 10, 1, device=base.device)
        parameters = {name: value for name, value in tuned.named_parameters() if value.requires_grad}
        parameters.update({f"binary_head.{name}": value for name, value in head.named_parameters()})

        def loss(indices):
            batch = [rows[index] for index in indices]
            logits = frame_logits(adapter, base, head, batch, evidence)
            targets = logits.new_tensor([row["label"] for row in batch])
            return F.binary_cross_entropy_with_logits(logits, targets)

        def export(destination):
            tuned.save_pretrained(destination / "adapter", safe_serialization=True)
            torch.save(head.state_dict(), destination / "head.pt")

        _loop(args, rows, parameters, lambda index: loss([index]), export, settings, checkpoint, loss_batch=loss)


def dino_sample(row, epoch, index):
    image = open_rgb(row["path"])
    views = five_views(image.size)
    view = views[(index + epoch - 1) % len(views)]
    if any(0 < intersection(view.box, box) < area(box) for box in row["boxes"]):
        view = views[0]
    ox, oy, *_ = view.box
    width, height = view.size
    local = []
    for box in row["boxes"]:
        if intersection(view.box, box) == area(box):
            x0, y0, x1, y1 = box
            local.append(((x0+x1-2*ox)/(2*width), (y0+y1-2*oy)/(2*height),
                          (x1-x0)/width, (y1-y0)/height))
    return image.crop(view.box), local


def train_dino(cfg, args, settings, checkpoint, rows, epoch):
    with loaded(lambda: Dino(cfg)) as detector:
        model = detector.model.train()
        for module in (model.model.backbone, model.model.text_backbone):
            module.requires_grad_(False).eval()
        parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
        device = next(model.parameters()).device

        def loss(indices):
            images, boxes = zip(*(dino_sample(rows[index], epoch, index) for index in indices), strict=True)
            labels = [{"boxes": torch.tensor(value, dtype=torch.float32, device=device).reshape(-1, 4),
                       "class_labels": torch.zeros(len(value), dtype=torch.long, device=device)} for value in boxes]
            inputs = detector.processor(images=list(images), text=[DINO_PHRASE + "."] * len(images),
                                        size={"shortest_edge": detector.side, "longest_edge": detector.side},
                                        return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(**inputs, labels=labels).loss

        _loop(args, rows, parameters, lambda index: loss([index]), lambda _: None, settings, checkpoint, loss_batch=loss)


def epoch_inference(cfg, destination, gate_dir, dino_dir, subsets, evidence, group, epoch, common_ids):
    if (destination / "metrics.json").is_file():
        return
    gate = read_checkpoint(gate_dir).directory
    logits = {}
    with loaded(lambda: Instruct(cfg, gate / "adapter")) as adapter, torch.inference_mode():
        base = adapter.model.get_base_model()
        head = torch.nn.Linear(base.config.text_config.hidden_size + 10, 1, device=base.device)
        head.load_state_dict(torch.load(gate / "head.pt", map_location="cpu", weights_only=True))
        for status, rows in subsets.items():
            logits[status] = []
            for start in range(0, len(rows), 4):
                logits[status].extend(frame_logits(adapter, base, head, rows[start:start+4], evidence).float().tolist())
    cleanup()
    outputs = {}
    with loaded(lambda: Dino(cfg)) as detector:
        weights = torch.load(read_checkpoint(dino_dir).directory / "training_state.pt",
                             map_location="cpu", weights_only=True)["trainable"]
        unexpected = detector.model.load_state_dict(weights, strict=False).unexpected_keys
        if unexpected:
            raise ValueError(f"Unexpected DINO parameters: {unexpected}")
        del weights
        for status, rows in subsets.items():
            outputs[status] = []
            for start in range(0, len(rows), 2):
                batch = rows[start:start+2]
                detections = batched_detections([open_rgb(row["path"]) for row in batch], detector)
                for row, candidate, score in zip(batch, detections, logits[status][start:start+2], strict=True):
                    overlap = max((iou(candidate["box"], box) for box in row["boxes"]), default=0) if candidate else 0
                    outputs[status].append({"id": row["id"], "date": row["date"], "label": row["label"],
                                            "logit": score, "candidate": candidate, "iou": overlap})
                if start % 100 == 0:
                    print(f"{group} epoch {epoch}: {status} inference {len(outputs[status])}/{len(rows)}", flush=True)
    cleanup()
    threshold = select_threshold(outputs["val"], 0.05)
    metrics = {"epoch": epoch, "group": group, "threshold_logit": threshold, "validation_fpr_budget": 0.05}
    for status, rows in outputs.items():
        for row in rows:
            row["gate_positive"] = row["logit"] >= threshold
            row["boxes"] = [row["candidate"]["box"]] if row["gate_positive"] and row["candidate"] else []
        jsonl_dump(destination / f"{status}.jsonl", rows)
        metrics[status] = inference_summary(rows, threshold)
    if "test" in outputs:
        paired = [row for row in outputs["test"] if row["id"] in common_ids]
        metrics["common_test"] = inference_summary(paired, threshold)
    json_dump(destination / "metrics.json", metrics)
    print(f"{group} epoch {epoch} validation: {metrics['val']}", flush=True)


def inference_summary(rows, threshold):
    positive = np.asarray([row["logit"] for row in rows if row["label"]])
    negative = np.asarray([row["logit"] for row in rows if not row["label"]])
    differences = positive[:, None] - negative
    return {**partition_metrics(rows, threshold),
            "gate_auc": float(((differences > 0).sum() + 0.5 * (differences == 0).sum()) /
                              differences.size) if differences.size else None,
            "dino_top1_correct": sum(row["label"] and row["iou"] >= .5 for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("shuffled", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with native BF16 is required.")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    cfg = load_config()
    cfg = replace(cfg, models={**cfg.models, "instruct_4bit": False, "instruct_bf16": True,
                              "embedding_8bit": False, "embedding_bf16": True,
                              "embedding_batch_size": 4, "dino_side": 320})
    frames = read_frames(args.source)
    assignments, shared = compare_splits(frames, read_frames(args.shuffled))
    raw = {row["frame_id"]: row for row in jsonl_read(args.source)}
    cohorts = {}
    for group, split in assignments.items():
        parts = {part: [frames[key] for key in sorted(frames) if split[key] == part]
                 for part in ("train", "val", "test")}
        if args.pilot:
            parts = {part: [row for label in (0, 1) for row in
                            [item for item in rows if item["label"] == label][:8 if part == "train" else 2]]
                     for part, rows in parts.items()}
        train = parts["train"]
        source = [{**raw[row["id"]], "image": str(row["path"].resolve()), "capture_id": row["capture"],
                   "group_id": row["capture"], "split": "train"} for row in train]
        pairs = [row for pair in paired_roi_pairs(source) for row in _comparison_rows(*pair)
                 if row["kind"] == "image_image"]
        cohorts[group] = parts, pairs
    setup = {"epochs": args.epochs, "pilot": args.pilot, "groups": {
        name: {"frames": {part: len(rows) for part, rows in parts.items()}, "embedding_triplets": len(pairs)}
        for name, (parts, pairs) in cohorts.items() }, "common_test_frames": len(shared),
        "model_paths": {name: str(cfg.paths[name]) for name in ("embedding", "instruct", "dino")},
        "image_side": cfg.models["image_side"], "dino_side": cfg.models["dino_side"],
        "source_sha256": digest(args.source), "global_sha256": digest(args.shuffled)}
    setup_path = args.out / "setup.json"
    if setup_path.is_file() and setup != json_read(setup_path):
        raise ValueError("Changed training data or settings in an existing run.")
    json_dump(setup_path, setup)
    common_ids = set(shared)
    for epoch in range(1, args.epochs+1):
        for group, (parts, pairs) in cohorts.items():
            root = args.out / group
            stage = root / f"epoch-{epoch:02d}"
            train = parts["train"]
            eval_parts = {"val": parts["val"]}
            if epoch == args.epochs:
                eval_parts["test"] = parts["test"]
            embedding = phase(root, "train-embedding", epoch, pairs, group, args.epochs, 2,
                              lambda a, s, c: _embedding_lora(a, cfg, pairs, s, c), args.pilot)
            evidence = retrieval_evidence(cfg, [*train, *(row for rows in eval_parts.values() for row in rows)],
                                          train, adapter_path(embedding), stage / "retrieval.npz",
                                          4 if args.pilot else 48)
            cleanup()
            gate = phase(root, "train-instruct", epoch, train, group, args.epochs, 2,
                         lambda a, s, c: train_gate(cfg, a, s, c, train, evidence), args.pilot)
            dino = phase(root, "train-dino", epoch, train, group, args.epochs, 2,
                         lambda a, s, c: train_dino(cfg, a, s, c, train, epoch), args.pilot)
            epoch_inference(cfg, stage / "inference", gate, dino, eval_parts, evidence, group, epoch, common_ids)
    json_dump(args.out / "completed.json", {"epochs": args.epochs, "groups": list(cohorts)})


if __name__ == "__main__":
    main()
