"""Compare the original candidate reviewer with Top-1-only reviewer training."""

import argparse
from collections import Counter
from pathlib import Path
import random

import numpy as np
import torch

from aurora_qwen.adapters import Instruct, loaded
from aurora_qwen.five_view_experiment import fit_head, frame_score, read_frames, select_threshold
from aurora_qwen.text_prompt_experiment import configuration

from fusion_experiment import Policy, read_jsonl, replay, write_json, write_jsonl
from qwen_candidate_review import BUDGETS, candidate_records, dino_rows, image_scores, measures, request
from strict_date_recheck import batch_features, paired_stats


def training_top1(rows):
    chosen = []
    for row in rows:
        if not row["candidates"]:
            continue
        for box in candidate_records([{**row, "candidates": row["candidates"][:1]}]):
            if not row["label"]:
                group = "background"
            elif box["iou"] >= .50:
                group = "matched"
            elif box["iou"] <= .20:
                group = "wrong_box"
            else:
                continue
            chosen.append({**box, "group": group, "target": int(group == "matched")})
    return chosen


def match_sample_size(rows):
    rng = random.Random(42)
    groups = {name: [i for i, row in enumerate(rows) if row["group"] == name]
              for name in ("matched", "wrong_box", "background")}
    wrong = groups["wrong_box"]
    if len(wrong) > 1024:
        raise ValueError("Matched-size protocol expects fewer than 1,024 wrong boxes")
    selection = rng.sample(groups["matched"], 1024) + wrong + rng.sample(groups["background"], 1024 - len(wrong))
    return sorted(selection)


def extract(cfg, train, frames, adapter, output, batch):
    dest = output / "train-top1-visual-features.npy"
    if dest.is_file():
        x = np.load(dest, allow_pickle=False)
        if len(x) != len(train):
            raise ValueError("Saved feature count differs from the training manifest")
        return x
    blocks = []
    with loaded(lambda: Instruct(cfg, adapter)) as model, torch.inference_mode():
        for start in range(0, len(train), batch):
            items = train[start:start + batch]
            blocks.append(batch_features(model, [request(frames, row, None) for row in items]))
            if start == 0 or start % (batch * 25) == 0 or start + batch >= len(train):
                print(f"Instruct Top-1 features {min(start + batch, len(train))}/{len(train)}", flush=True)
    x = np.concatenate(blocks)
    np.save(dest, x, allow_pickle=False)
    return x


def build_review_scores(held, previous, heads):
    results = {}
    for part, rows in held.items():
        inputs = read_jsonl(previous / f"{part}-review-inputs.jsonl")
        vectors = np.load(previous / f"{part}-visual-features.npy", allow_pickle=False)
        if [r["key"] for r in inputs] != [r["key"] for r in candidate_records(rows)] or len(vectors) != len(inputs):
            raise ValueError("Frozen evaluation features do not match the candidate set")
        top_indices = [index for index, row in enumerate(inputs) if row["rank"] == 1]
        top_inputs = [inputs[i] for i in top_indices]
        top_vectors = vectors[top_indices]
        results[part] = {"A_DINO": dino_rows(rows)}
        for name, head in heads.items():
            scores = [frame_score(vec, head) for vec in top_vectors]
            results[part][name] = image_scores(rows, top_inputs, scores)["top1_review"]
    return results


def evaluate(scores, output):
    outcomes = {}
    for budget in BUDGETS:
        thresholds = {name: select_threshold(values, budget) for name, values in scores["val"].items()}
        predictions = {}
        for part, cases in scores.items():
            predictions[part] = {}
            for name, rows in cases.items():
                threshold = thresholds[name]
                evaluated = list(replay(rows, Policy(threshold, threshold)))
                for old, new in zip(rows, evaluated, strict=True):
                    new["source_rank"] = old["source_rank"]
                predictions[part][name] = evaluated
                write_jsonl(output / f"{part}-{budget}-{name}.jsonl", evaluated)
        aggregates = {part: {name: measures(rows) for name, rows in methods.items()} for part, methods in predictions.items()}
        for part, group in scores.items():
            ceiling = sum(row["label"] and row["iou"] >= .50 for row in group["A_DINO"])
            for item in aggregates[part].values():
                item["correct_top1_rejected"] = ceiling - item["hits"]["0.50"]
        test = predictions["test"]
        outcomes[str(budget)] = {**aggregates, "thresholds": thresholds, "paired_test_vs_old_head": {
            name: paired_stats(test["B_old_head"], test[name]) for name in ("B_top1_matched_size", "B_top1_full")}}
    return outcomes


def matched_error_curve(group):
    # This is a descriptive test curve. Its thresholds must not be deployed.
    negative = sum(not row["label"] for row in group["A_DINO"])
    curve = {}
    for limit in (4, 9, 17, 19, 32):
        entries = {}
        for name, rows in group.items():
            threshold = select_threshold(rows, (limit + .25) / negative)
            positive = [r for r in rows if r["candidate"] and r["logit"] >= threshold]
            entries[name] = {"true_hits_iou50": sum(r["label"] and r["iou"] >= .50 for r in positive),
                             "false_boxes": sum(not r["label"] for r in positive)}
        curve[str(limit)] = entries
    return curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("strict_run", type=Path)
    parser.add_argument("previous_review", type=Path)
    parser.add_argument("topk", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_frames(args.manifest)
    source = read_jsonl(args.previous_review / "train-top5.jsonl")
    if [row["id"] for row in source] != [key for key, v in frames.items() if v["split"] == "train"]:
        raise ValueError("Training proposal set crosses observation splits")
    train = training_top1(source)
    subset = match_sample_size(train)
    write_jsonl(args.out / "training-top1.jsonl", train)
    write_json(args.out / "matched-subset.json", [train[i]["key"] for i in subset])
    summary_train = {"full": Counter(row["group"] for row in train),
                     "matched_size": Counter(train[i]["group"] for i in subset)}
    print(f"Training Top-1 composition: {summary_train}", flush=True)
    cfg = configuration(args.config)
    x = extract(cfg, train, frames, args.strict_run / "instruct-e2/adapter", args.out, args.batch)
    with np.load(args.previous_review / "visual-head.npz", allow_pickle=False) as f:
        heads = {"B_old_head": {name: f[name] for name in f.files}}
    for name, indices in (("B_top1_matched_size", subset), ("B_top1_full", list(range(len(train))))):
        h = fit_head(x[indices], [train[i]["target"] for i in indices])
        np.savez_compressed(args.out / f"{name}.npz", **h)
        heads[name] = h
        print(f"Fitted {name}: {len(indices)} samples", flush=True)
    held = {part: read_jsonl(args.topk / f"{part}-top5.jsonl") for part in ("val", "test")}
    scores = build_review_scores(held, args.previous_review, heads)
    outcomes = evaluate(scores, args.out)
    write_json(args.out / "top1_review_summary.json", {
        "training_groups": summary_train, "train_dates": len({row["date"] for row in train}), "frozen_qwen": True,
        "feature_batch_size": args.batch, "excluded_positive_iou_interval": [.20, .50],
        "previously_examined_test_dates": True, "primary_validation_negative_budget": .05, "results": outcomes,
        "matched_test_error_curve": {"deployable_thresholds": False, "points": matched_error_curve(scores["test"])},
    })
    print("Top-1 specialization comparison complete", flush=True)


if __name__ == "__main__":
    main()
