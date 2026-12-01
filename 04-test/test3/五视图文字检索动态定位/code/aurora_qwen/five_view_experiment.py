"""Controlled split comparison for a frame gate followed by five-view DINO."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import math
from pathlib import Path
import random

import numpy as np

from .adapters import Dino, Instruct, loaded
from .config import load_config
from .geometry import five_views, iou, pixel_box
from .paired_splits import _capture_and_version
from .prompts import Request
from .storage import (
    atomic_write, digest, json_dump, json_read, jsonl_dump, jsonl_read,
    model_stamp, open_rgb, save_npz, stable_digest,
)


PROMPT = "这是一张全天空极光图像。判断是否可见局部回卷或旋绕的极光亮弧，并区分普通折返、交叉和相邻弧带。"
DINO_PHRASE = "locally curling auroral arc"
PARTITIONS = ("train", "val", "test")


def read_frames(manifest):
    frames = {}
    for row in jsonl_read(manifest):
        if row.get("complete") is not True:
            continue
        label = row["manual_frame_label"]
        if label not in {"auroral_vortex", "non_vortex"}:
            continue
        capture, version = _capture_and_version(row)
        boxes = [pixel_box(region["box"], row["size_wh"]) for region in row["regions"]
                 if region["status"] == "supports_vortex"]
        if None in boxes or bool(boxes) != (label == "auroral_vortex"):
            raise ValueError(f"Inconsistent frame label or boxes: {row['frame_id']}")
        key = row["frame_id"]
        if key in frames:
            raise ValueError(f"Repeated frame ID: {key}")
        frames[key] = {
            "id": key, "capture": capture, "version": version, "date": row["date"],
            "sha256": row["sha256"], "path": manifest.parent / row["image"],
            "label": int(bool(boxes)), "boxes": boxes, "split": row["split"],
        }
    return frames


def compare_splits(source, shuffled):
    if source.keys() != shuffled.keys():
        raise ValueError("The two manifests must contain the same eligible frame IDs.")
    versions = defaultdict(dict)
    for key, row in source.items():
        other = shuffled[key]
        if any(row[field] != other[field] for field in ("sha256", "label", "boxes", "capture", "version")):
            raise ValueError(f"Manifests disagree on frame content or labels: {key}")
        group = versions[row["capture"]]
        if row["version"] in group:
            raise ValueError(f"Repeated version at a capture: {key}")
        group[row["version"]] = key

    by_capture = {}
    for capture, group in sorted(versions.items()):
        order = sorted(group)
        if len(order) < 3:
            raise ValueError(f"Fewer than three variants at capture {capture}")
        random.Random(f"42:{capture}").shuffle(order)
        for version, partition in zip(order, ("val", "test") + ("train",) * (len(order) - 2)):
            by_capture[group[version]] = partition
    assignments = {
        "within_capture_s42": by_capture,
        "global_image_s43": {key: row["split"] for key, row in shuffled.items()},
    }
    for name, split in assignments.items():
        if set(split.values()) != set(PARTITIONS):
            raise ValueError(f"Invalid partition names or empty partition in {name}")
        hashes = defaultdict(set)
        for key, partition in split.items():
            hashes[source[key]["sha256"]].add(partition)
        if any(len(values) > 1 for values in hashes.values()):
            raise ValueError(f"Exact bytes occur in multiple partitions in {name}")
    common = sorted(key for key in source if all(split[key] == "test" for split in assignments.values()))
    if not common:
        raise ValueError("No common test frames.")
    return assignments, common


def audit_splits(frames, assignments, common):
    audit = {}
    for name, split in assignments.items():
        train_captures = {frames[key]["capture"] for key in split if split[key] == "train"}
        audit[name] = {
            "counts": {part: dict(Counter("positive" if frames[key]["label"] else "negative"
                                         for key in split if split[key] == part)) for part in PARTITIONS},
            "test_with_train_capture": sum(split[key] == "test" and frames[key]["capture"] in train_captures
                                           for key in split),
            "common_test_with_train_capture": sum(frames[key]["capture"] in train_captures for key in common),
        }
    return {"assignments": audit, "common_frames": len(common),
            "common_positive": sum(frames[key]["label"] for key in common)}


def frame_features(image, instruct):
    return instruct.frame_vector(Request([image], ["full"], PROMPT, [], 1))


def best_detection(image, dino):
    best = None
    for view in five_views(image.size):
        raw = dino.detect(image.crop(view.box), DINO_PHRASE)
        for query, (score, coords) in enumerate(zip(raw["scores"], raw["boxes"], strict=True)):
            score = float(score)
            local = pixel_box([float(value) for value in coords], view.size)
            if local and math.isfinite(score) and (best is None or score > best["score"]):
                best = {"box": view.original(local), "score": score, "view": view.id, "query": query}
    return best


def batched_detections(images, dino, phrases=None):
    """Batch the same fixed views while preserving the sequential selection rules."""
    import torch

    view_groups = [five_views(image.size) for image in images]
    views = [view for group in view_groups for view in group]
    crops = [image.crop(view.box) for image, group in zip(images, view_groups, strict=True) for view in group]
    texts = [DINO_PHRASE + "."] * len(crops) if phrases is None else [
        phrase for phrase, group in zip(phrases, view_groups, strict=True) for _ in group]
    inputs = dino.processor(images=crops, text=texts, padding=True,
                            size={"shortest_edge": dino.side, "longest_edge": dino.side},
                            return_tensors="pt").to(dino.device)
    with torch.inference_mode():
        output = dino.model(**inputs)
        scores = output.logits.float().sigmoid().amax(dim=-1).cpu().numpy()
        boxes = output.pred_boxes.float().cpu()
    centers, spans = boxes[..., :2], boxes[..., 2:]
    local = torch.cat((centers - spans / 2, centers + spans / 2), dim=-1)
    sizes = torch.tensor([(*view.size, *view.size) for view in views])
    local = (local * sizes[:, None, :]).numpy()
    best = [None] * len(images)
    for view_index, (view, all_scores, all_boxes) in enumerate(zip(views, scores, local, strict=True)):
        image_index = view_index // len(view_groups[0])
        for query in np.argsort(-all_scores, kind="stable"):
            score = float(all_scores[query])
            if not math.isfinite(score):
                continue
            if best[image_index] is not None and score <= best[image_index]["score"]:
                break
            box = pixel_box([float(value) for value in all_boxes[query]], view.size)
            if box:
                best[image_index] = {"box": view.original(box), "score": score, "view": view.id,
                                     "query": int(query)}
                break
    return best


def fit_head(vectors, labels):
    import torch
    from torch.nn import functional as F

    if set(labels) != {0, 1} or not np.isfinite(vectors).all():
        raise ValueError("Training needs both frame classes and finite vectors.")
    mean = vectors.mean(axis=0)
    scale = vectors.std(axis=0).clip(min=1e-4)
    data = torch.from_numpy((vectors - mean) / scale)
    target = torch.tensor(labels, dtype=data.dtype)
    head = torch.nn.Linear(data.shape[1], 1)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = head(data).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, target) + 0.001 * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return {"mean": mean, "scale": scale, "weight": head.weight.detach().numpy()[0].copy(),
            "bias": np.float32(head.bias.detach().item())}


def frame_score(vector, head):
    logit = float(((vector - head["mean"]) / head["scale"]) @ head["weight"] + head["bias"])
    if not math.isfinite(logit):
        raise ValueError("Non-finite frame logit.")
    return logit


def predict_frame(image, instruct, detector, head, threshold):
    """Production decision path. Detector creation can be deferred via a factory."""
    logit = frame_score(frame_features(image, instruct), head)
    if logit < threshold:
        return {"gate_positive": False, "logit": logit, "boxes": [], "dino_called": False}
    candidate = best_detection(image, detector())
    return {"gate_positive": True, "logit": logit, "boxes": [candidate["box"]] if candidate else [],
            "dino_called": True, "candidate": candidate}


def select_threshold(rows, negative_budget):
    negatives = sum(not row["label"] for row in rows)
    if not negatives or negatives == len(rows):
        raise ValueError("Validation requires both frame classes.")
    allowed = math.floor(negatives * negative_budget)
    ordered = sorted((row for row in rows if row["candidate"] is not None),
                     key=lambda row: -row["logit"])
    if not ordered:
        raise ValueError("DINO returned no valid candidates on validation.")
    selected = math.nextafter(max(row["logit"] for row in rows), math.inf)
    hits = errors = 0
    best = (0, 0)
    index = 0
    while index < len(ordered):
        threshold = ordered[index]["logit"]
        while index < len(ordered) and ordered[index]["logit"] == threshold:
            row = ordered[index]
            hits += row["label"] and row["iou"] >= 0.5
            errors += not row["label"]
            index += 1
        if errors > allowed:
            break
        if (hits, -errors) > best:
            best, selected = (hits, -errors), threshold
    return selected


def partition_metrics(rows, threshold):
    result = Counter()
    for row in rows:
        positive = row["label"] == 1
        gate = row["logit"] >= threshold
        box = gate and row["candidate"] is not None
        hit = box and row["iou"] >= 0.5
        result["positive" if positive else "negative"] += 1
        result["gate_tp"] += positive and gate
        result["gate_fp"] += not positive and gate
        result["true_box"] += positive and hit
        result["negative_with_box"] += not positive and box
        result["positive_rejected"] += positive and not gate
        result["positive_without_candidate"] += positive and gate and not box
        result["positive_with_wrong_box"] += positive and box and not hit
    positive, negative = result["positive"], result["negative"]
    return {**result, "gate_recall": result["gate_tp"] / positive if positive else None,
            "gate_fpr": result["gate_fp"] / negative if negative else None,
            "hit_rate_iou50": result["true_box"] / positive if positive else None,
            "negative_box_rate": result["negative_with_box"] / negative if negative else None}


def use_cached_features(cfg, frames, folder):
    identity = stable_digest({"model": model_stamp(cfg.paths["instruct"]), "prompt": PROMPT,
                              "side": cfg.models["image_side"], "bf16": cfg.models["instruct_bf16"],
                              "4bit": cfg.models["instruct_4bit"], "pool": "last-prompt-position"})
    folder = folder / identity
    pending = {key: row for key, row in frames.items() if not (folder / (row["sha256"] + ".npy")).is_file()}
    if pending:
        with loaded(lambda: Instruct(cfg)) as model:
            for count, row in enumerate(pending.values(), 1):
                vector = frame_features(open_rgb(row["path"]), model)
                atomic_write(folder / (row["sha256"] + ".npy"), lambda handle: np.save(handle, vector))
                if count == 1 or count % 100 == 0 or count == len(pending):
                    print(f"Instruct features {count}/{len(pending)}", flush=True)
    vectors = {key: np.load(folder / (row["sha256"] + ".npy"), allow_pickle=False) for key, row in frames.items()}
    return vectors, identity


def run_comparison(cfg, frames, assignments, common, out, budget, detector_batch=1):
    vectors, feature_identity = use_cached_features(cfg, frames, out / "features")
    heads = {}
    for name, split in assignments.items():
        train = sorted(key for key in split if split[key] == "train")
        heads[name] = fit_head(np.stack([vectors[key] for key in train]), [frames[key]["label"] for key in train])
    evaluation = sorted(key for key in frames if any(split[key] != "train" for split in assignments.values()))
    candidates = {}
    detector_identity = stable_digest({"model": model_stamp(cfg.paths["dino"]), "phrase": DINO_PHRASE,
                                       "device": cfg.models["dino_device"],
                                       "side": cfg.models["dino_side"], "views": "full-4x55pct-ceil",
                                       "detector_batch": detector_batch})
    with loaded(lambda: Dino(cfg)) as dino:
        for start in range(0, len(evaluation), detector_batch):
            batch = evaluation[start:start + detector_batch]
            pending = {}
            for key in batch:
                row = frames[key]
                path = out / "dino" / detector_identity / (row["sha256"] + ".json")
                if path.is_file():
                    candidates[key] = json_read(path)
                else:
                    pending[key] = path
            if pending:
                images = [open_rgb(frames[key]["path"]) for key in pending]
                detections = (batched_detections(images, dino) if detector_batch > 1
                              else [best_detection(images[0], dino)])
                for (key, path), candidate in zip(pending.items(), detections, strict=True):
                    candidates[key] = candidate
                    json_dump(path, candidate)
            end = start + len(batch)
            if start == 0 or start // 100 != end // 100 or end == len(evaluation):
                print(f"Five-view DINO {end}/{len(evaluation)}", flush=True)
    results = {}
    common_keys = set(common)
    for name, split in assignments.items():
        head = heads[name]
        subsets = {part: [] for part in ("val", "test")}
        for key in evaluation:
            partition = split[key]
            if partition == "train":
                continue
            candidate = candidates[key]
            truth = frames[key]
            overlap = max((iou(candidate["box"], box) for box in truth["boxes"]), default=0.0) if candidate else 0.0
            subsets[partition].append({"id": key, "date": truth["date"], "capture": truth["capture"],
                                       "label": truth["label"], "truth_boxes": truth["boxes"],
                                       "logit": frame_score(vectors[key], head), "iou": overlap,
                                       "candidate": candidate})
        threshold = select_threshold(subsets["val"], budget)
        save_npz(out / name / "head.npz", **head, threshold=threshold, feature_identity=feature_identity)
        for part, rows in subsets.items():
            for row in rows:
                row["gate_positive"] = row["logit"] >= threshold
                row["boxes"] = [row["candidate"]["box"]] if row["gate_positive"] and row["candidate"] else []
            jsonl_dump(out / name / f"{part}.jsonl", rows)
        results[name] = {"threshold_logit": threshold,
                         **{part: partition_metrics(rows, threshold) for part, rows in subsets.items()},
                         "common_test": partition_metrics([row for row in subsets["test"] if row["id"] in common_keys],
                                                          threshold)}
    json_dump(out / "metrics.json", {"negative_budget": budget, "feature_identity": feature_identity,
                                    "detector_identity": detector_identity, "results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original labeled split.jsonl")
    parser.add_argument("shuffled", type=Path, help="Global image shuffle seed-43 split.jsonl")
    parser.add_argument("out", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dino-model", type=Path)
    parser.add_argument("--negative-budget", type=float, default=0.05)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--local-4bit", action="store_true", help="Local smoke tests only; formal default is BF16")
    parser.add_argument("--pilot-per-cell", type=int, default=0,
                        help="Sample at most this many frames per label and pair of split roles")
    parser.add_argument("--detector-batch", type=int, default=1, help="Original frames per DINO GPU batch")
    args = parser.parse_args()
    if not 0 <= args.negative_budget < 1:
        parser.error("--negative-budget must be in [0, 1)")
    if args.pilot_per_cell < 0:
        parser.error("--pilot-per-cell must be nonnegative")
    if args.detector_batch < 1:
        parser.error("--detector-batch must be positive")
    frames = read_frames(args.source)
    assignments, common = compare_splits(frames, read_frames(args.shuffled))
    if args.pilot_per_cell:
        cells = defaultdict(list)
        for key, row in sorted(frames.items()):
            roles = tuple(split[key] for split in assignments.values())
            cells[(*roles, row["label"])].append(key)
        rng = random.Random(42)
        selected = {key for cell in cells.values()
                    for key in rng.sample(cell, min(len(cell), args.pilot_per_cell))}
        frames = {key: row for key, row in frames.items() if key in selected}
        assignments = {name: {key: split[key] for key in frames} for name, split in assignments.items()}
        common = [key for key in common if key in selected]
    audit = audit_splits(frames, assignments, common)
    audit["pilot_per_cell"] = args.pilot_per_cell
    audit["source_manifest_sha256"] = digest(args.source)
    audit["global_image_manifest_sha256"] = digest(args.shuffled)
    json_dump(args.out / "split_audit.json", audit)
    common_set = set(common)
    jsonl_dump(args.out / "comparison_frames.jsonl", (
        {"id": key, "sha256": row["sha256"], "date": row["date"], "capture": row["capture"],
         "common_test": key in common_set, "splits": {name: split[key] for name, split in assignments.items()}}
        for key, row in sorted(frames.items())
    ))
    if args.audit_only:
        return
    cfg = load_config(args.config) if args.config else load_config()
    cfg = replace(cfg, models={**cfg.models, "instruct_4bit": args.local_4bit,
                              "instruct_bf16": not args.local_4bit})
    if args.dino_model:
        cfg = replace(cfg, paths={**cfg.paths, "dino": args.dino_model.resolve()})
    run_comparison(cfg, frames, assignments, common, args.out, args.negative_budget, args.detector_batch)


if __name__ == "__main__":
    main()
