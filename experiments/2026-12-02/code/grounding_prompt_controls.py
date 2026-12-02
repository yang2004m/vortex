"""Compare routed, shuffled and annotation-oracle prompts on unseen observation dates."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import random

import numpy as np
import torch

from aurora_qwen.adapters import Dino, loaded
from aurora_qwen.five_view_experiment import batched_detections, fit_head, read_frames
from aurora_qwen.geometry import area, iou
from aurora_qwen.storage import open_rgb
from aurora_qwen.text_prompt_experiment import FIXED, configuration

from fusion_experiment import read_json, read_jsonl, write_json, write_jsonl
from grounding_alignment import target_text


CUES = (
    "partly surrounding a darker interior",
    "with a dark gap between nearby bright strands",
    "with a hook-shaped curved tip",
    "with a bright segment turning back",
)
STEM = "a locally curling auroral arc, "
LOCATE_ZH = "请定位图中局部回卷的极光亮弧。"
LOCATE_EN = "locate the locally curling auroral arc."


def grounded_sentence(text):
    # The processor uses an ASCII period to distinguish a batch from a single label list.
    return text.rstrip(".。") + "."


def annotation_text(raw):
    regions = [r for r in raw["regions"] if r["status"] == "supports_vortex" and r.get("caption_zh")]
    if not regions:
        return ""
    return " ".join(max(regions, key=lambda r: area(r["box"]))["caption_zh"].split())


def fit_routes(features, ids, annotations):
    eligible = [(index, target_text(annotations[key])) for index, key in enumerate(ids) if annotations.get(key)]
    x = features[[index for index, _ in eligible]]
    heads = []
    for cue in CUES:
        labels = [int(cue in target) for _, target in eligible]
        if min(sum(labels), len(labels) - sum(labels)) < 10:
            raise ValueError(f"Insufficient training examples for {cue}")
        weights = fit_head(x, labels)
        heads.append(weights)
        print(f"Training cue {cue}: {sum(labels)}/{len(labels)}", flush=True)
    return heads


def route(features, heads, fallback):
    x = np.stack([((features - h["mean"]) / h["scale"]) @ h["weight"] + h["bias"] for h in heads], axis=1)
    return [STEM + CUES[index] + "." if value[index] >= 0 else fallback
            for value, index in zip(x, x.argmax(axis=1), strict=True)]


def shuffle_dates(rows, values):
    rng = random.Random(42)
    by_date = defaultdict(list)
    for index, row in enumerate(rows):
        by_date[row["date"]].append(index)
    dates = sorted(by_date)
    rng.shuffle(dates)
    order = []
    for date in dates:
        indices = by_date[date]
        rng.shuffle(indices)
        order.extend(indices)
    offset = max(map(len, by_date.values()))
    if offset * 2 > len(order):
        raise ValueError("One date dominates the evaluation")
    shuffled = [None] * len(rows)
    for left, right in zip(order, order[offset:] + order[:offset], strict=True):
        if rows[left]["date"] == rows[right]["date"]:
            raise ValueError("A shuffled prompt donor comes from the original date")
        shuffled[left] = values[right]
    return shuffled


def infer(cfg, rows, frames, prompt_sets):
    predictions = {name: [] for name in prompt_sets}
    seen = [dict() for _ in rows]
    with loaded(lambda: Dino(cfg)) as detector:
        tokenizer = detector.processor.tokenizer
        text_limit = int(getattr(detector.model.config, "max_text_len", 256))
        tokens = {}
        for name, prompts in prompt_sets.items():
            unique = sorted(set(prompt for prompt in prompts if prompt))
            encoded = tokenizer(unique, add_special_tokens=True, truncation=False, return_attention_mask=False)
            lengths = [len(ids) for ids in encoded["input_ids"]]
            tokens[name] = {"model_limit": text_limit, "max_tokens": max(lengths),
                            "unique_prompts": len(unique),
                            "unique_over_limit": sum(length > text_limit for length in lengths),
                            "mean_unknown_fraction": float(np.mean([
                                ids.count(tokenizer.unk_token_id) / max(len(ids) - 2, 1)
                                for ids in encoded["input_ids"]]))}
        for start in range(0, len(rows), 2):
            batch = rows[start:start + 2]
            images = [open_rgb(frames[row["id"]]["path"]) for row in batch]
            for name, prompts in prompt_sets.items():
                request = [(i, prompt) for i, prompt in enumerate(prompts[start:start + len(batch)]) if prompt]
                pending = [(i, prompt) for i, prompt in request if prompt not in seen[start + i]]
                if pending:
                    candidates = batched_detections([images[i] for i, _ in pending], detector, [p for _, p in pending])
                    for (i, prompt), candidate in zip(pending, candidates, strict=True):
                        seen[start + i][prompt] = candidate
                for i, prompt in request:
                    row = batch[i]
                    candidate = seen[start + i][prompt]
                    overlap = max((iou(candidate["box"], box) for box in frames[row["id"]]["boxes"]),
                                  default=0.0) if candidate else 0.0
                    predictions[name].append({"id": row["id"], "label": row["label"], "date": row["date"],
                                              "gate": row["gate"], "candidate": candidate, "iou": overlap,
                                              "prompt": prompt})
            if start == 0 or start % 80 == 0 or start + 2 >= len(rows):
                print(f"Five-view DINO {min(start + 2, len(rows))}/{len(rows)}", flush=True)
    return predictions, tokens


def compare(base, new):
    base_rows = {r["id"]: r for r in base}
    groups = defaultdict(lambda: [0, 0])
    gains = losses = 0
    for row in new:
        if not row["label"]:
            continue
        diff = int(row["iou"] >= .5) - int(base_rows[row["id"]]["iou"] >= .5)
        stat = groups[row["date"]]
        stat[0] += diff
        stat[1] += 1
        gains += diff > 0
        losses += diff < 0
    dates = np.asarray(list(groups.values()))
    sampled = dates[np.random.default_rng(42).integers(len(dates), size=(5000, len(dates)))].sum(axis=1)
    return {"gain": gains, "loss": losses, "date_bootstrap_95pct_pp":
            np.percentile(100 * sampled[:, 0] / sampled[:, 1], [2.5, 97.5]).tolist()}


def summarize(rows):
    pos = [r for r in rows if r["label"]]
    neg = [r for r in rows if not r["label"]]
    return {"test_frames": len(rows), "positives": len(pos), "negatives": len(neg),
            "hits_iou50": sum(r["iou"] >= .50 for r in pos), "hits_iou75": sum(r["iou"] >= .75 for r in pos),
            "mean_positive_iou": float(np.mean([r["iou"] for r in pos])),
            "hits_with_shared_gate": sum(r["gate"] and r["iou"] >= .50 for r in pos),
            "negative_boxes_with_shared_gate": sum(bool(r["candidate"]) and r["gate"] for r in neg),
            "prompt_counts": Counter(r["prompt"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("strict_results", type=Path)
    parser.add_argument("dino", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("prior_pilot", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    frames = read_frames(args.manifest)
    parts = {name: {r["date"] for r in frames.values() if r["split"] == name} for name in ("train", "val", "test")}
    if parts["train"] & parts["test"] or parts["val"] & parts["test"] or parts["train"] & parts["val"]:
        raise ValueError("Date partitions overlap")
    annotations = {row["frame_id"]: annotation_text(row) for row in read_jsonl(args.manifest)
                   if row["frame_id"] in frames and frames[row["frame_id"]]["label"]}
    setup = read_json(args.strict_results / "setup.json")
    train_ids = setup["head_training_ids"]
    if any(frames[key]["split"] != "train" for key in train_ids):
        raise ValueError("Route supervision is not strictly training-only")
    train = np.load(args.strict_results / "features-train.npy", allow_pickle=False)
    test = np.load(args.strict_results / "features-test.npy", allow_pickle=False)
    rows = read_jsonl(args.strict_results / "test-raw.jsonl")
    if [row["id"] for row in rows] != [key for key, row in frames.items() if row["split"] == "test"]:
        raise ValueError("Unexpected test feature row order")
    if len(train_ids) != len(train) or len(rows) != len(test):
        raise ValueError("Feature count and manifest disagree")
    shared = read_json(args.strict_results / "policies.json")["hard_gate"]["threshold"]
    for row in rows:
        row["gate"] = row["logit"] >= shared
    fixed = read_json(args.prior_pilot / "modal_prompt_control.json")["fixed_phrase_chosen_by_validation_frequency"]
    dynamic = route(test, fit_routes(train, train_ids, annotations), fixed)
    own = [annotations.get(row["id"], "") for row in rows]
    if any(not caption for row, caption in zip(rows, own, strict=True) if row["label"]):
        raise ValueError("A positive test frame lacks its original description")
    prompts = {
        "original_fixed": [FIXED] * len(rows),
        "strong_fixed": [fixed] * len(rows),
        "routed_dynamic": dynamic,
        "shuffled_routed": shuffle_dates(rows, dynamic),
        "own_cn_caption": [grounded_sentence(caption) if caption else None for caption in own],
        "own_cn_plus_localize_cn": [grounded_sentence(LOCATE_ZH + caption) if caption else None for caption in own],
        "own_cn_plus_localize_en": [grounded_sentence(LOCATE_EN + " " + caption) if caption else None for caption in own],
        "own_groundable_en": [target_text(caption) if caption else None for caption in own],
    }
    cfg = configuration(args.config)
    cfg = replace(cfg, paths={**cfg.paths, "dino": args.dino})
    predictions, tokens = infer(cfg, rows, frames, prompts)
    metrics = {name: summarize(items) for name, items in predictions.items()}
    for name, items in metrics.items():
        if name.startswith("own_"):
            # Own-caption conditions run on positives only, with post hoc annotations.
            items.pop("negative_boxes_with_shared_gate")
        items.pop("prompt_counts")
    comparisons = {name: compare(predictions["strong_fixed"], items) for name, items in predictions.items()
                   if name != "strong_fixed"}
    comparisons["routed_vs_shuffled"] = compare(predictions["shuffled_routed"], predictions["routed_dynamic"])
    audit = {"test_dates": len(parts["test"]), "modes": metrics, "vs_strong_fixed": comparisons,
             "tokenization": tokens, "dynamic_prompt_counts": Counter(dynamic),
             "strong_fixed": fixed, "own_cn_instruction": LOCATE_ZH, "own_en_instruction": LOCATE_EN}
    write_json(args.out / "comparison.json", audit)
    for name, values in predictions.items():
        write_jsonl(args.out / f"{name}.jsonl", values)
    print({key: value["hits_iou50"] for key, value in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()
