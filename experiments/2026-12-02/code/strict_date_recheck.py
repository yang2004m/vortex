"""Revalidate score fusion on observation dates isolated from model training."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from aurora_qwen.adapters import Dino, Instruct, loaded, render_request
from aurora_qwen.five_view_experiment import batched_detections, fit_head, frame_score, read_frames, select_threshold
from aurora_qwen.geometry import iou
from aurora_qwen.joint_experiment import cleanup
from aurora_qwen.storage import open_rgb
from aurora_qwen.text_prompt_experiment import FIXED, annotated_entries, configuration, gallery_and_evidence, make_request

from fusion_experiment import Policy, calibration, metrics, read_jsonl, replay, write_json, write_jsonl


def split_audit(parts):
    date_sets = {name: {row["date"] for row in rows} for name, rows in parts.items()}
    hash_sets = {name: {row["sha256"] for row in rows} for name, rows in parts.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if date_sets[a] & date_sets[b] or hash_sets[a] & hash_sets[b]:
            raise ValueError(f"Observation dates or exact image bytes overlap: {a} / {b}")
    return {name: {"frames": len(rows), "positives": sum(row["label"] for row in rows),
                   "dates": sorted(date_sets[name])} for name, rows in parts.items()}


def head_rows(train):
    shuffled = train.copy()
    random.Random(42).shuffle(shuffled)
    target = min(384, *(len({row["capture"] for row in train if row["label"] == label})
                        for label in (0, 1)))
    if target < 2:
        raise ValueError("The head requires both classes from multiple training captures")
    chosen = []
    for label in (0, 1):
        seen = set()
        for row in shuffled:
            if row["label"] == label and row["capture"] not in seen:
                chosen.append(row)
                seen.add(row["capture"])
                if len(seen) == target:
                    break
    return chosen


def batch_features(wrapper, requests):
    parts = [render_request(wrapper.processor, request, wrapper.cfg)[0] for request in requests]
    widths = [item["input_ids"].shape[-1] for item in parts]
    longest = max(widths)
    pad = wrapper.processor.tokenizer.pad_token_id
    text = {key: torch.cat([F.pad(item[key], (longest - width, 0), value=pad if key == "input_ids" else 0)
                            for item, width in zip(parts, widths, strict=True)])
            for key in ("input_ids", "attention_mask")}
    vision = {key: torch.cat([item[key] for item in parts]) for key in ("pixel_values", "image_grid_thw")}
    if any(set(item) != text.keys() | vision.keys() for item in parts):
        raise ValueError("Unexpected Qwen processor fields")
    base = wrapper.model.get_base_model()
    batch = {key: value.to(base.device) for key, value in {**text, **vision}.items()}
    features = base.model(**batch, use_cache=False, return_dict=True).last_hidden_state[:, -1].float()
    return F.layer_norm(features, (features.shape[-1],)).cpu().numpy()


def features_by_split(cfg, adapter, parts, refs, output, batch_size):
    features = {}
    with loaded(lambda: Instruct(cfg, adapter)) as model, torch.inference_mode():
        for name, rows in parts.items():
            dest = output / ("features-" + name + ".npy")
            if dest.exists():
                features[name] = np.load(dest, allow_pickle=False)
                continue
            blocks = []
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                blocks.append(batch_features(model, [make_request(row, refs[row["id"]]) for row in batch]))
                if start == 0 or start % (batch_size * 25) == 0 or start + batch_size >= len(rows):
                    print(f"Instruct {name} {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)
            features[name] = np.concatenate(blocks)
            np.save(dest, features[name], allow_pickle=False)
    return features


def detect(detector, part, rows, features, head, output):
    dest = output / f"{part}-raw.jsonl"
    if dest.exists():
        records = read_jsonl(dest)
        if [row["id"] for row in records] != [row["id"] for row in rows]:
            raise ValueError("Saved detection records disagree with input frame order")
        return records
    inputs = []
    for start in range(0, len(rows), 2):
        batch = rows[start:start + 2]
        candidates = batched_detections([open_rgb(row["path"]) for row in batch], detector, [FIXED] * len(batch))
        for index, (row, candidate) in enumerate(zip(batch, candidates, strict=True), start):
            overlap = max((iou(candidate["box"], box) for box in row["boxes"]), default=0.0) if candidate else 0.0
            inputs.append({key: row[key] for key in ("id", "date", "label")}
                          | {"logit": frame_score(features[index], head), "candidate": candidate, "iou": overlap})
        if start % 100 == 0 or start + 2 >= len(rows):
            print(f"DINO {part} {len(inputs)}/{len(rows)}", flush=True)
    write_jsonl(dest, inputs)
    return inputs


def paired_stats(baseline, revised):
    by_date = defaultdict(lambda: [0, 0, 0, 0])
    gains = losses = 0
    for old, new in zip(baseline, revised, strict=True):
        if old["id"] != new["id"]:
            raise ValueError("Results aren't paired by frame")
        row = by_date[old["date"]]
        if old["label"]:
            difference = int(new["output_iou"] >= .50) - int(old["output_iou"] >= .50)
            row[0] += difference
            row[1] += 1
            gains += difference > 0
            losses += difference < 0
        else:
            row[2] += int(bool(new["boxes"])) - int(bool(old["boxes"]))
            row[3] += 1
    dates = np.asarray(list(by_date.values()), dtype=float)
    draw = np.random.default_rng(42).integers(len(dates), size=(5000, len(dates)))
    values = dates[draw].sum(axis=1)
    intervals = [np.percentile(100 * values[values[:, n] > 0, d] / values[values[:, n] > 0, n],
                               [2.5, 97.5]).tolist() for d, n in ((0, 1), (2, 3))]
    return {"gained_hits": gains, "lost_hits": losses, "hit_difference_95pct_pp": intervals[0],
            "false_box_difference_95pct_pp": intervals[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strict_run", type=Path)
    parser.add_argument("dino_checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    start = perf_counter()
    source = args.strict_run / "split.jsonl"
    frames = read_frames(source)
    parts = {name: [row for row in frames.values() if row["split"] == name] for name in ("train", "val", "test")}
    audit = split_audit(parts)
    selection = {"train": head_rows(parts["train"]), "val": parts["val"], "test": parts["test"]}
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_paths = {"embedding": args.strict_run / "embedding-e2/adapter",
                        "instruct": args.strict_run / "instruct-e2/adapter", "dino": args.dino_checkpoint}
    split_report = {"manifest_sha256": sha256(source.read_bytes()).hexdigest(), "splits": audit,
                    "checkpoints": {key: str(value) for key, value in checkpoint_paths.items()},
                    "head_training_ids": [row["id"] for row in selection["train"]],
                    "validation_negative_budget": .05, "validation_cascade_call_budget": .60}
    setup = args.output / "setup.json"
    if setup.exists() and json.loads(setup.read_text(encoding="utf-8")) != split_report:
        raise ValueError("Output directory contains a different experiment setup")
    write_json(setup, split_report)
    print("Date audit passed", {name: (len(rows), len(audit[name]["dates"])) for name, rows in parts.items()}, flush=True)
    annotations = {row["frame_id"]: row for row in read_jsonl(source)}
    bank = annotated_entries(parts["train"], annotations)
    print(f"Train-only text bank: {len(bank)} descriptions; head train: {len(selection['train'])} images", flush=True)
    cfg = configuration(args.config)
    cfg = replace(cfg, paths={**cfg.paths, "dino": checkpoint_paths["dino"]})
    evidence = gallery_and_evidence(cfg, checkpoint_paths["embedding"], bank,
                                    [row for rows in selection.values() for row in rows], args.output / "retrieval")
    print(f"Retrieval complete: {len(evidence)}", flush=True)
    cleanup()
    features = features_by_split(cfg, checkpoint_paths["instruct"], selection, evidence, args.output, args.batch)
    cleanup()
    head = fit_head(features["train"], [row["label"] for row in selection["train"]])
    np.savez_compressed(args.output / "linear_head.npz", **head)
    with loaded(lambda: Dino(cfg)) as detector:
        val = detect(detector, "val", parts["val"], features["val"], head, args.output)
        old_threshold = select_threshold(val, .05)
        policies = {"hard_gate": Policy(old_threshold, old_threshold),
                    "full_fusion": calibration(val, None, .05),
                    "cascade_fusion": calibration(val, .60, .05)}
        write_json(args.output / "policies.json", {name: asdict(policy) for name, policy in policies.items()})
        print("Policies locked from validation; starting test detections", flush=True)
        test = detect(detector, "test", parts["test"], features["test"], head, args.output)
    scores, predictions = {}, {}
    for name, policy in policies.items():
        scores[name] = {}
        for part, rows in (("val", val), ("test", test)):
            results = list(replay(rows, policy))
            write_jsonl(args.output / f"{part}-{name}.jsonl", results)
            scores[name][part] = metrics(results)
            if part == "test":
                predictions[name] = results
    paired = {name: paired_stats(predictions["hard_gate"], predictions[name])
              for name in ("full_fusion", "cascade_fusion")}
    count_equal = sum(a["boxes"] == b["boxes"] for a, b in
                      zip(predictions["full_fusion"], predictions["cascade_fusion"], strict=True))
    report = {"splits": audit, "config_sha256": sha256(args.config.read_bytes()).hexdigest(),
              "head_train_images": len(selection["train"]), "bank_size": len(bank),
              "scores": scores, "paired_by_date": paired, "fusion_outputs_equal": count_equal,
              "duration_seconds": perf_counter() - start}
    write_json(args.output / "strict_date_summary.json", report)
    print(json.dumps({"scores": scores, "paired_by_date": paired, "fusion_outputs_equal": count_equal}), flush=True)


if __name__ == "__main__":
    main()
