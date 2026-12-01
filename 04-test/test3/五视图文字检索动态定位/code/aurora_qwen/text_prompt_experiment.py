"""Train and evaluate five-view caption retrieval with image-conditioned grounding prompts."""

import argparse
from dataclasses import replace
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch.nn import functional as F

from .adapters import Dino, Embedder, Instruct, RETRIEVAL_INSTRUCTION, loaded, peft_module, render_request
from .checkpoints import read_checkpoint
from .config import load_config
from .dataset import _comparison_rows
from .five_view_experiment import DINO_PHRASE, batched_detections, compare_splits, read_frames, select_threshold
from .geometry import area, five_views, intersection, iou
from .joint_experiment import adapted_vectors, adapter_path, cleanup, inference_summary, phase
from .paired_splits import paired_roi_pairs
from .prompts import Request
from .storage import digest, json_dump, json_read, jsonl_dump, jsonl_read, open_rgb, save_npz
from .training import _embedding_lora, _loop


FIXED = DINO_PHRASE + "."
INSTRUCTION = (
    "看输入的完整极光图，判断是否可见局部回卷。检索描述来自其他观测，只作形态参考。"
    "核查亮弧、卷头、返回段与暗区，区分普通折返、交叉和临近亮弧。"
    "如能定位涡旋，只输出一条英文视觉定位描述，用于在图中寻找回卷区域。"
    "描述可包含局部几何和连通性细节，保持一个目标，并避免依赖全图方位。"
)
SHAPE_PROMPTS = {
    "return": "bright auroral arc curling back locally with a distinct returning bright segment close to the curved tip.",
    "inward": "bright auroral arc with a compact inward curved end turning toward the interior of the local bend.",
    "opposite": "locally curved auroral arc with opposing bright segments near the visible curl and its adjacent return bend.",
    "arc": "locally curling section of a bright auroral arc, centered on the curved segment and its closest returning bright edge.",
}


def clean_prompt(value):
    """Validate one English description without applying the legacy 16-word cap."""
    words = " ".join(value.strip().lower().rstrip(".").split())
    if not re.fullmatch(r"[a-z]+(?:[ ,'-]+[a-z]+){2,39}", words):
        return FIXED, True
    if not any(term in words for term in ("auror", "arc", "band")) or not re.search(r"curl|curv|spiral|wrap|wind|hook|bend|return", words):
        return FIXED, True
    return words + ".", False


def description(region):
    text = region.get("caption_zh") or region.get("evidence") or ""
    return " ".join(text.split())[:300]


def annotated_entries(train, annotations, limit=192):
    """Build balanced text banks at full-frame and local-window scales."""
    pools = {(view, label): [] for view in ("full", "local") for label in (0, 1)}
    items = train.copy()
    random.Random(42).shuffle(items)
    for row in items:
        raw = annotations[row["id"]]
        regions = raw["regions"] if row["label"] else raw["candidate_reviews"]
        status = "supports_vortex" if row["label"] else "other_shape"
        regions = [region for region in regions if region["status"] == status and description(region)]
        for scale in ("full", "local"):
            pool = pools[scale, row["label"]]
            if len(pool) >= limit or any(entry["capture"] == row["capture"] for entry in pool):
                continue
            eligible = regions
            if scale == "local":
                windows = five_views(tuple(raw["size_wh"]))[1:]
                eligible = [region for region in regions if any(
                    intersection(tile.box, region["box"]) == area(region["box"]) for tile in windows)]
            if eligible:
                region = max(eligible, key=lambda item: area(item["box"]))
                pool.append({"capture": row["capture"], "id": str(region["case_id"]), "text": description(region),
                             "label": row["label"], "scale": scale})
        if all(len(pool) >= limit for pool in pools.values()):
            break
    if any(len(pool) < 2 for pool in pools.values()):
        raise ValueError("Each class and view scale needs references from at least two captures.")
    return [entry for pool in pools.values() for entry in pool]


def gallery_and_evidence(cfg, adapter, entries, rows, out):
    evidence_path = out / "evidence.jsonl"
    if evidence_path.is_file():
        return {row["id"]: row["references"] for row in jsonl_read(evidence_path)}
    out.mkdir(parents=True, exist_ok=True)
    texts = [{"text": entry["text"], "instruction": RETRIEVAL_INSTRUCTION} for entry in entries]
    with loaded(lambda: Embedder(cfg, adapter)) as encoder:
        vectors = np.concatenate([encoder._vectors(texts[start:start+8]) for start in range(0, len(texts), 8)])
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        save_npz(out / "text_bank.npz", embeddings=vectors)
        jsonl_dump(out / "text_bank.jsonl", entries)
        evidence = {}
        for start in range(0, len(rows), 4):
            batch = rows[start:start+4]
            images = [open_rgb(row["path"]) for row in batch]
            all_views = [image.crop(tile.box) for image in images for tile in five_views(image.size)]
            views = adapted_vectors(encoder, all_views).reshape(len(batch), 5, -1)
            for row, image, query_vectors in zip(batch, images, views, strict=True):
                evidence[row["id"]] = retrieve(row["capture"], image.size, query_vectors, entries, vectors)
            if start == 0 or (start+4) % 200 == 0:
                print(f"Retrieval {len(evidence)}/{len(rows)}", flush=True)
    jsonl_dump(evidence_path, ({"id": key, "references": value} for key, value in evidence.items()))
    return evidence


def retrieve(capture, size, queries, entries, vectors):
    scores = queries @ vectors.T
    chosen = {}
    for view_index, tile in enumerate(five_views(size)):
        scale = "full" if view_index == 0 else "local"
        for label in (1, 0):
            eligible = [i for i, entry in enumerate(entries) if
                        entry["capture"] != capture and entry["scale"] == scale and entry["label"] == label]
            if eligible:
                index = max(eligible, key=lambda i: scores[view_index, i])
                entry = entries[index]
                score = float(scores[view_index, index])
                key = " ".join(entry["text"].casefold().split())
                if key not in chosen or chosen[key]["score"] < score:
                    chosen[key] = {**entry, "view": tile.id, "score": score}
    ranked = sorted(chosen.values(), key=lambda entry: -entry["score"])
    return [entry for label in (1, 0) for entry in [r for r in ranked if r["label"] == label][:2]]


def make_request(row, refs):
    labels = {"full": "整图", "upper_left": "左上", "upper_right": "右上",
              "lower_left": "左下", "lower_right": "右下"}
    # Keep class tags out of the prompt so the retrieved reference is visual evidence.
    text = "\n".join(f"{labels[ref['view']]}参考描述：{ref['text']}" for ref in refs)
    return Request([open_rgb(row["path"])], ["full"], text + "\n" + INSTRUCTION, [], 1)


def new_head(model):
    return torch.nn.Linear(model.config.text_config.hidden_size, 1, device=model.device)


def batch_instruct_loss(base, head, prepared, labels, pad_token):
    widths = [item["input_ids"].shape[1] for item, _ in prepared]
    width = max(widths)
    text_keys = ("input_ids", "attention_mask")
    vision_keys = ("pixel_values", "image_grid_thw")
    if any(set(item) != {*text_keys, *vision_keys} for item, _ in prepared):
        raise ValueError("Unexpected Qwen image/text processor fields.")
    batch = {
        name: torch.cat([F.pad(item[name], (width - size, 0), value=pad_token if name == "input_ids" else 0)
                         for (item, _), size in zip(prepared, widths, strict=True)])
        for name in text_keys
    }
    batch.update({name: torch.cat([item[name] for item, _ in prepared]) for name in vision_keys})
    batch = {name: tensor.to(base.device) for name, tensor in batch.items()}
    hidden = base.model(**batch, use_cache=False, return_dict=True).last_hidden_state
    boundaries = [width if start is None else width - size + start
                  for (_, start), size in zip(prepared, widths, strict=True)]
    slots = torch.arange(len(prepared), device=base.device)
    positions = torch.tensor(boundaries, device=base.device) - 1
    pooled = F.layer_norm(hidden[slots, positions].float(), (hidden.shape[-1],))
    score = head(pooled).flatten()
    losses = F.binary_cross_entropy_with_logits(score, score.new_tensor(labels), reduction="none")

    replies = [(i, start) for i, ((_, boundary), start) in enumerate(zip(prepared, boundaries, strict=True))
               if boundary is not None]
    if replies:
        tokens = torch.cat([batch["input_ids"][i, start:] for i, start in replies])
        suffix = torch.cat([hidden[i, start-1:-1] for i, start in replies])
        token_losses = F.cross_entropy(base.lm_head(suffix).float(), tokens, reduction="none")
        # Preserve the original objective: average each reply first, then average frames.
        reply_losses = torch.stack([values.mean() for values in token_losses.split([width-start for _, start in replies])])
        losses = losses.index_add(0, slots.new_tensor([i for i, _ in replies]), 0.5 * reply_losses)
    return losses.mean()


def train_instruct(cfg, args, settings, checkpoint, rows, evidence, annotations, initial):
    with loaded(lambda: Instruct(cfg)) as wrapper:
        tuned = peft_module().PeftModel.from_pretrained(wrapper.model, str(initial), is_trainable=True)
        base = tuned.get_base_model()
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        tuned.train()
        head = new_head(base)
        parameters = {name: p for name, p in tuned.named_parameters() if p.requires_grad}
        parameters.update({f"head.{name}": p for name, p in head.named_parameters()})

        def prepare(row):
            target = None
            if row["label"]:
                positives = [r for r in annotations[row["id"]]["regions"] if r["status"] == "supports_vortex"]
                region = max(positives, key=lambda item: area(item["box"]))
                target = SHAPE_PROMPTS.get(region.get("morphology"), FIXED)
            return render_request(wrapper.processor, make_request(row, evidence[row["id"]]), cfg, target)

        def loss_batch(indices):
            group = [rows[index] for index in indices]
            return batch_instruct_loss(base, head, [prepare(row) for row in group], [row["label"] for row in group],
                                       wrapper.processor.tokenizer.pad_token_id)

        def export(path):
            tuned.save_pretrained(path / "adapter", safe_serialization=True)
            torch.save(head.state_dict(), path / "head.pt")

        _loop(args, rows, parameters, lambda index: loss_batch([index]), export, settings, checkpoint,
              loss_batch=loss_batch)


def load_dino(cfg, directory):
    detector = Dino(cfg)
    source = read_checkpoint(directory).directory
    state = torch.load(source / "training_state.pt", weights_only=True, map_location="cpu")
    keys = detector.model.load_state_dict(state["trainable"], strict=False)
    if keys.unexpected_keys:
        raise ValueError(f"Unexpected DINO parameters: {keys.unexpected_keys}")
    return detector


def load_head(model, checkpoint):
    head = new_head(model)
    head.load_state_dict(torch.load(checkpoint / "head.pt", weights_only=True, map_location="cpu"))
    return head.eval()


def score_and_prompt(wrapper, head, request, threshold=None):
    vector = torch.as_tensor(wrapper.frame_vector(request), device=head.weight.device)
    score = float(head(F.layer_norm(vector, vector.shape)).item())
    if threshold is not None and score < threshold:
        return {"logit": score, "prompt": None, "raw_prompt": None, "used_fallback": False}
    response = wrapper.answer(request)
    prompt, fallback = clean_prompt(response["answer"]) if not response["truncated"] else (FIXED, True)
    return {"logit": score, "prompt": prompt, "raw_prompt": response["answer"], "used_fallback": fallback}


def predict(cfg, image_path, stage, dino_checkpoint, capture):
    retrieval = stage / "retrieval"
    entries = list(jsonl_read(retrieval / "text_bank.jsonl"))
    with np.load(retrieval / "text_bank.npz", allow_pickle=False) as saved:
        vectors = saved["embeddings"]
    image = open_rgb(image_path)
    with loaded(lambda: Embedder(cfg, adapter_path(stage / "train-embedding"))) as encoder:
        queries = adapted_vectors(encoder, [image.crop(view.box) for view in five_views(image.size)])
        refs = retrieve(capture, image.size, queries, entries, vectors)
    threshold = json_read(stage / "inference" / "metrics.json")["threshold_logit"]
    checkpoint = read_checkpoint(stage / "train-instruct").directory
    with loaded(lambda: Instruct(cfg, checkpoint / "adapter")) as wrapper, torch.inference_mode():
        head = load_head(wrapper.model.get_base_model(), checkpoint)
        result = score_and_prompt(wrapper, head, make_request({"path": image_path}, refs), threshold)
    cleanup()
    positive = result["logit"] >= threshold
    candidate = None
    if positive:
        with loaded(lambda: load_dino(cfg, dino_checkpoint)) as detector:
            candidate, = batched_detections([image], detector, [result["prompt"]])
    return {**result, "gate_positive": positive, "candidate": candidate,
            "boxes": [candidate["box"]] if candidate else [], "references": refs}


def evaluate(cfg, out, tuned, dino_checkpoint, parts, evidence, common, limit):
    path = out / "metrics.json"
    if path.is_file():
        return
    checkpoint = read_checkpoint(tuned).directory
    rows = [row for subset in parts.values() for row in subset]
    with loaded(lambda: Instruct(cfg, checkpoint / "adapter")) as wrapper, torch.inference_mode():
        head = load_head(wrapper.model.get_base_model(), checkpoint)
        for index, row in enumerate(rows, 1):
            request = make_request(row, evidence[row["id"]])
            row.update(score_and_prompt(wrapper, head, request))
            if index == 1 or index % 100 == 0:
                print(f"Instruct inference {index}/{len(rows)}", flush=True)
    cleanup()
    predictions = {part: {"fixed": [], "dynamic": []} for part in parts}
    with loaded(lambda: load_dino(cfg, dino_checkpoint)) as detector:
        for part, subset in parts.items():
            for start in range(0, len(subset), 2):
                batch = subset[start:start+2]
                images = [open_rgb(row["path"]) for row in batch]
                for mode in ("fixed", "dynamic"):
                    phrases = [row["prompt"] if mode == "dynamic" else FIXED for row in batch]
                    detections = batched_detections(images, detector, phrases)
                    for row, phrase, candidate in zip(batch, phrases, detections, strict=True):
                        overlap = max((iou(candidate["box"], box) for box in row["boxes"]), default=0) if candidate else 0
                        predictions[part][mode].append({
                            "id": row["id"], "date": row["date"], "label": row["label"], "logit": row["logit"],
                            "candidate": candidate, "iou": overlap, "prompt": phrase, "raw_prompt": row["raw_prompt"],
                            "used_fallback": row["used_fallback"], "references": evidence[row["id"]],
                        })
                if start % 100 == 0:
                    print(f"DINO {part} {min(start+2,len(subset))}/{len(subset)}", flush=True)
    threshold = select_threshold(predictions["val"]["dynamic"], .05)
    metrics = {"threshold_logit": threshold, "validation_negative_box_budget": .05, "pilot": limit}
    for part, modes in predictions.items():
        metrics[part] = {}
        for mode, subset in modes.items():
            for row in subset:
                row["gate_positive"] = row["logit"] >= threshold
                row["boxes"] = [row["candidate"]["box"]] if row["gate_positive"] and row["candidate"] else []
            jsonl_dump(out / f"{part}-{mode}.jsonl", subset)
            metrics[part][mode] = inference_summary(subset, threshold)
            if mode == "dynamic":
                metrics[part][mode]["fallback_frames"] = sum(row["used_fallback"] for row in subset)
            if part == "test":
                metrics.setdefault("common_test", {})[mode] = inference_summary(
                    [row for row in subset if row["id"] in common], threshold)
    json_dump(path, metrics)


def configuration(config=None):
    cfg = load_config(config) if config else load_config()
    return replace(cfg, models={**cfg.models, "instruct_4bit": False, "instruct_bf16": True,
                                "embedding_8bit": False, "embedding_bf16": True,
                                "embedding_batch_size": 4, "dino_side": 320, "max_new_tokens": 64})


def validate_run_setup(out, setup, extend_completed, resume_after=None):
    path = out / "setup.json"
    if not path.is_file():
        if extend_completed:
            raise ValueError("An extension requires a completed experiment.")
        json_dump(path, setup)
        return 0
    original = json_read(path)
    if original == setup and not extend_completed:
        return 0
    if (not extend_completed or not (out / "completed.json").is_file() or
            original["epochs"] >= setup["epochs"] or {**original, "epochs": setup["epochs"]} != setup):
        raise ValueError("Changed data, baseline or configuration in an existing experiment.")
    start = original["epochs"] if resume_after is None else resume_after
    if not original["epochs"] <= start < setup["epochs"]:
        raise ValueError("The resume epoch must precede the target epoch.")
    marker = out / ("continuation.json" if resume_after is None else f"continuation-{start:02d}.json")
    extension = {"from_epoch": start, "target_epoch": setup["epochs"], "constant_lr": 5e-6}
    if marker.is_file() and json_read(marker) != extension:
        raise ValueError("The existing continuation has a different training budget.")
    elif not marker.is_file():
        if json_read(out / "completed.json")["epochs"] != start:
            raise ValueError("The requested resume epoch must finish before extension.")
        json_dump(marker, extension)
    return start


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("experiment")
    one_image = commands.add_parser("predict")
    one_image.add_argument("image", type=Path)
    one_image.add_argument("stage", type=Path)
    one_image.add_argument("dino_checkpoint", type=Path)
    one_image.add_argument("output", type=Path)
    one_image.add_argument("--capture")
    for command in (training, one_image):
        command.add_argument("--config", type=Path)
    training.add_argument("source", type=Path)
    training.add_argument("shuffled", type=Path)
    training.add_argument("baseline", type=Path)
    training.add_argument("out", type=Path)
    training.add_argument("--epochs", type=int, default=5)
    training.add_argument("--extend-completed", action="store_true")
    training.add_argument("--resume-after-epoch", type=int)
    training.add_argument("--validation-only", action="store_true")
    training.add_argument("--embedding-micro-batch", type=int, choices=(1, 2, 4, 8), default=8)
    training.add_argument("--instruct-micro-batch", type=int, choices=(1, 2, 4, 8), default=8)
    training.add_argument("--pilot", action="store_true")
    args = parser.parse_args(argv)
    cfg = configuration(args.config)
    if args.command == "predict":
        match = re.search(r"N[0-9]{8}G[0-9]{6}", args.image.name, re.I)
        capture = args.capture or (match.group(0).upper() if match else None)
        json_dump(args.output, predict(cfg, args.image, args.stage, args.dino_checkpoint, capture))
        return
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.resume_after_epoch is not None and not args.extend_completed:
        parser.error("--resume-after-epoch requires --extend-completed")
    frames = read_frames(args.source)
    assignments, shared = compare_splits(frames, read_frames(args.shuffled))
    annotations = {row["frame_id"]: row for row in jsonl_read(args.source)}
    setup = {"epochs": args.epochs, "pilot": args.pilot, "source_sha256": digest(args.source),
             "shuffle_sha256": digest(args.shuffled), "baseline": str(args.baseline.resolve()),
             "embedding_micro_batch": args.embedding_micro_batch, "instruct_micro_batch": args.instruct_micro_batch,
             "effective_batch": 8}
    original_epochs = validate_run_setup(args.out, setup, args.extend_completed, args.resume_after_epoch)
    resume_lr = 5e-6 if original_epochs else None
    for epoch in range(original_epochs + 1, args.epochs+1):
        for group, assignment in assignments.items():
            parts = {part: [frames[key].copy() for key in sorted(frames) if assignment[key] == part]
                     for part in ("train", "val", "test")}
            if args.pilot:
                counts = {"train": 8, "val": 2, "test": 2}
                parts = {part: [row for label in (0, 1) for row in
                                [item for item in subset if item["label"] == label][:counts[part]]]
                         for part, subset in parts.items()}
            train = parts.pop("train")
            source = [{**annotations[row["id"]], "image": str(row["path"].resolve()),
                       "capture_id": row["capture"], "group_id": row["capture"], "split": "train"} for row in train]
            pairs = [pair for triple in paired_roi_pairs(source) for pair in _comparison_rows(*triple)]
            root = args.out / group
            stage = root / f"epoch-{epoch:02d}"
            embedding = phase(root, "train-embedding", epoch, pairs, group, args.epochs, args.embedding_micro_batch,
                              lambda a, s, c: _embedding_lora(a, cfg, pairs, s, c), args.pilot, continuation_lr=resume_lr)
            bank = annotated_entries(train, annotations, 4 if args.pilot else 192)
            held_out = parts if epoch == args.epochs and not args.validation_only else {"val": parts["val"]}
            rows = [*train, *(row for subset in held_out.values() for row in subset)]
            evidence = gallery_and_evidence(cfg, adapter_path(embedding), bank, rows, stage / "retrieval")
            cleanup()
            baseline = args.baseline / group / "epoch-05"
            initial = adapter_path(baseline / "train-instruct")
            tuned = phase(root, "train-instruct", epoch, train, group, args.epochs, args.instruct_micro_batch,
                          lambda a, s, c: train_instruct(cfg, a, s, c, train, evidence, annotations, initial), args.pilot,
                          continuation_lr=resume_lr)
            evaluate(cfg, stage / "inference", tuned, baseline / "train-dino", held_out,
                     evidence, set(shared), args.pilot)
    json_dump(args.out / "completed.json", {"epochs": args.epochs, "groups": list(assignments)})


if __name__ == "__main__":
    main()
