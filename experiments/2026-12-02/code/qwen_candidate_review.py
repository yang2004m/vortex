"""Train and compare Qwen candidate-box heads with and without retrieved descriptions."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from aurora_qwen.adapters import Embedder, Instruct, loaded
from aurora_qwen.five_view_experiment import fit_head, frame_score, read_frames, select_threshold
from aurora_qwen.joint_experiment import adapted_vectors, cleanup
from aurora_qwen.prompts import Request
from aurora_qwen.storage import open_rgb
from aurora_qwen.text_prompt_experiment import configuration

from fusion_experiment import Policy, metrics, read_jsonl, replay, write_json, write_jsonl
from strict_date_recheck import batch_features, paired_stats


BUDGETS = (.01, .03, .05)
MARGIN = .20
FIXED_REQUEST = (
    "第一个图像是完整极光图，第二个图像是某个候选区域及其少量周边背景。"
    "只判断候选区域中央是否覆盖局部回卷的极光亮弧。核对卷头、返回亮段、暗区和连通性，"
    "区分普通折返、交叉亮弧和相邻亮带。完整图仅提供上下文。"
)


@lru_cache(maxsize=48)
def full_image(path):
    return open_rgb(path)


def crop(image, box):
    x1, y1, x2, y2 = box
    dx, dy = round((x2 - x1) * MARGIN), round((y2 - y1) * MARGIN)
    return image.crop((max(0, x1 - dx), max(0, y1 - dy), min(image.width, x2 + dx), min(image.height, y2 + dy)))


def candidate_records(rows):
    for row in rows:
        for rank, candidate in enumerate(row["candidates"], 1):
            yield {"key": f"{row['id']}:{rank}", "frame": row["id"], "date": row["date"], "rank": rank,
                   "box": candidate["box"], "iou": candidate["iou"], "image_label": row["label"]}


def training_candidates(rows, seed=42):
    pools = {"matched": [], "wrong_box": [], "background": []}
    for row in candidate_records(rows):
        if not row["image_label"]:
            pools["background"].append(row)
        elif row["iou"] >= .50:
            pools["matched"].append(row)
        elif row["iou"] <= .20:
            pools["wrong_box"].append(row)
    selected = []
    rng = random.Random(seed)
    for name, examples in pools.items():
        rng.shuffle(examples)
        cap = 1024 if name == "matched" else 512
        frames = Counter()
        chosen = []
        for row in examples:
            if frames[row["frame"]] >= 2:
                continue
            frames[row["frame"]] += 1
            chosen.append({**row, "training_group": name, "target": int(name == "matched")})
            if len(chosen) == cap:
                break
        if len(chosen) < .90 * cap:
            raise ValueError(f"Insufficient {name} proposals: {len(chosen)}")
        selected.extend(chosen)
    rng.shuffle(selected)
    return selected


def retrieval(cfg, frames, grouped, gallery, adapter, output):
    bank = list(read_jsonl(gallery / "text_bank.jsonl"))
    with np.load(gallery / "text_bank.npz", allow_pickle=False) as f:
        vectors = f["embeddings"]
    train = {row["capture"]: row["date"] for row in frames.values() if row["split"] == "train"}
    bank_dates = np.asarray([train[entry["capture"]] for entry in bank])
    by_group = np.asarray([entry["label"] if entry["scale"] == "local" else -1 for entry in bank])
    available = {}
    out = {}
    with loaded(lambda: Embedder(cfg, adapter)) as encoder:
        for part, rows in grouped.items():
            dest = output / f"{part}-references.jsonl"
            if dest.exists():
                records = read_jsonl(dest)
                if [r["key"] for r in records] != [r["key"] for r in rows]:
                    raise ValueError("Cached retrieval belongs to different candidates")
                out[part] = {r["key"]: r["references"] for r in records}
                continue
            result = []
            for start in range(0, len(rows), 16):
                chunk = rows[start:start + 16]
                images = [crop(full_image(frames[row["frame"]]["path"]), row["box"]) for row in chunk]
                scores = adapted_vectors(encoder, images) @ vectors.T
                for row, score in zip(chunk, scores, strict=True):
                    date = row["date"]
                    if date not in available:
                        available[date] = [np.flatnonzero((bank_dates != date) & (by_group == label))
                                           for label in (0, 1)]
                    chosen = [indices[score[indices].argmax()] for indices in available[date]]
                    # Present higher similarity first to avoid encoding labels through ordering.
                    chosen.sort(key=lambda index: -score[index])
                    result.append({"key": row["key"], "references": [
                        {"text": bank[index]["text"], "case": bank[index]["id"], "date": bank_dates[index]}
                        for index in chosen]})
                if start == 0 or start % 400 == 0 or start + 16 >= len(rows):
                    print(f"Embedding ROI retrieval {part} {len(result)}/{len(rows)}", flush=True)
            write_jsonl(dest, result)
            out[part] = {row["key"]: row["references"] for row in result}
    cleanup()
    return out


def request(frames, row, refs):
    image = full_image(frames[row["frame"]]["path"])
    signal = FIXED_REQUEST
    if refs:
        signal += "\n这些文字来自别的观测，只作形态对照：" + "\n".join(r["text"][:145] for r in refs)
    return Request([image, crop(image, row["box"])], ["full", "candidate"], signal, [], 2)


def extract_features(cfg, frames, grouped, gallery, adapter, output, batch):
    totals = {}
    all_features = {}
    with loaded(lambda: Instruct(cfg, adapter)) as encoder, torch.inference_mode():
        for mode in ("visual", "retrieval"):
            features = {}
            totals[mode] = {}
            for part, rows in grouped.items():
                dest = output / f"{part}-{mode}-features.npy"
                if dest.exists():
                    vector = np.load(dest, allow_pickle=False)
                    if len(vector) != len(rows):
                        raise ValueError("Cached feature size does not match input")
                    features[part] = vector
                    continue
                start_time = perf_counter()
                chunks = []
                refs = gallery[part] if mode == "retrieval" else {}
                for start in range(0, len(rows), batch):
                    requests = [request(frames, row, refs.get(row["key"])) for row in rows[start:start + batch]]
                    chunks.append(batch_features(encoder, requests))
                    if start == 0 or start % (batch * 40) == 0 or start + batch >= len(rows):
                        print(f"Instruct ROI {mode} {part} {min(start + batch, len(rows))}/{len(rows)}", flush=True)
                vector = np.concatenate(chunks)
                np.save(dest, vector, allow_pickle=False)
                features[part] = vector
                totals[mode][part] = perf_counter() - start_time
            all_features[mode] = features
    full_image.cache_clear()
    return all_features, totals


def image_scores(rows, candidates, scores):
    by_frame = {}
    for row, score in zip(candidates, scores, strict=True):
        by_frame.setdefault(row["frame"], []).append((row["rank"], float(score)))
    variants = {}
    for name in ("top1_review", "top5_review"):
        outputs = []
        for raw in rows:
            values = by_frame.get(raw["id"], [])
            if values:
                rank, score = values[0] if name == "top1_review" else max(values, key=lambda x: x[1])
                candidate = raw["candidates"][rank - 1]
            else:
                rank, score, candidate = 0, -1e9, None
            outputs.append({key: raw[key] for key in ("id", "date", "label")} | {
                "candidate": candidate, "iou": candidate["iou"] if candidate else 0.0, "logit": score, "source_rank": rank})
        variants[name] = outputs
    return variants


def dino_rows(rows):
    return [{key: row[key] for key in ("id", "date", "label", "candidate", "iou")} | {
        "source_rank": 1 if row["candidate"] else 0, "logit": row["candidate"]["score"] if row["candidate"] else -1.
    } for row in rows]


def report_methods(rows, grouped, scores, output):
    results = {}
    by_split = {}
    for part in ("val", "test"):
        visual = image_scores(rows[part], grouped[part], scores["visual"][part])
        retrieved = image_scores(rows[part], grouped[part], scores["retrieval"][part])
        by_split[part] = {"A_DINO": dino_rows(rows[part]), "B_Qwen_top1": visual["top1_review"],
                          "C_Qwen_top5": visual["top5_review"], "D_Qwen_top5_retrieval": retrieved["top5_review"]}
    for budget in BUDGETS:
        thresholds = {name: select_threshold(values, budget) for name, values in by_split["val"].items()}
        by_budget = {}
        for part, modes in by_split.items():
            by_budget[part] = {}
            for name, values in modes.items():
                applied = list(replay(values, Policy(thresholds[name], thresholds[name])))
                for original, row in zip(values, applied, strict=True):
                    row["source_rank"] = original["source_rank"]
                write_jsonl(output / f"{part}-{budget}-{name}.jsonl", applied)
                by_budget[part][name] = applied
        test = by_budget["test"]
        results[str(budget)] = {"thresholds": thresholds,
                                "val": {name: measures(items) for name, items in by_budget["val"].items()},
                                "test": {name: measures(items) for name, items in test.items()},
                                "paired_test": {f"{b}_versus_{a}": paired_stats(test[a], test[b])
                                                for a, b in (("A_DINO", "B_Qwen_top1"), ("B_Qwen_top1", "C_Qwen_top5"),
                                                             ("C_Qwen_top5", "D_Qwen_top5_retrieval"))}}
    return results


def measures(items):
    outcome = metrics(items)
    outcome.pop("dino_image_calls")
    outcome.pop("dino_view_inputs")
    outcome["hits_from_rank_2_to_5"] = sum(
        row["label"] and row["output_iou"] >= .50 and row["source_rank"] > 1 for row in items)
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("strict_run", type=Path)
    parser.add_argument("strict_results", type=Path)
    parser.add_argument("prior_topk", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    frames = read_frames(args.manifest)
    candidates = {part: read_jsonl((args.out if part == "train" else args.prior_topk) / f"{part}-top5.jsonl")
                  for part in ("train", "val", "test")}
    for part, values in candidates.items():
        expected = [key for key, value in frames.items() if value["split"] == part]
        if expected != [v["id"] for v in values]:
            raise ValueError("Candidate order and date partitions do not agree")
    grouped = {"train": training_candidates(candidates["train"])}
    grouped.update({part: list(candidate_records(candidates[part])) for part in ("val", "test")})
    for part, rows in grouped.items():
        write_jsonl(args.out / f"{part}-review-inputs.jsonl", rows)
        print(f"Candidate samples {part}: {len(rows)}", flush=True)
    cfg = configuration(args.config)
    refs = retrieval(cfg, frames, grouped, args.strict_results / "retrieval", args.strict_run / "embedding-e2/adapter", args.out)
    features, times = extract_features(cfg, frames, grouped, refs, args.strict_run / "instruct-e2/adapter", args.out, args.batch)
    targets = [row["target"] for row in grouped["train"]]
    review_scores = {}
    for name, parts in features.items():
        head = fit_head(parts["train"], targets)
        np.savez_compressed(args.out / f"{name}-head.npz", **head)
        review_scores[name] = {part: [frame_score(vec, head) for vec in parts[part]] for part in ("val", "test")}
        print(f"Trained candidate review head: {name}", flush=True)
    outcomes = report_methods(candidates, grouped, review_scores, args.out)
    write_json(args.out / "review_summary.json", {
        "frozen_qwen_backbones": True, "feature_batch_size": args.batch,
        "image_counts": {part: len(rows) for part, rows in candidates.items()},
        "candidate_counts": {part: len(rows) for part, rows in grouped.items()},
        "training_groups": Counter(row["training_group"] for row in grouped["train"]),
        "train_target_positive_iou": .50, "train_positive_frame_negative_iou": .20,
        "crop_margin": MARGIN, "feature_extraction_seconds": times,
        "test_previously_used_for_diagnostics": True, "metrics": outcomes,
    })
    print("A/B/C/D review comparison complete", flush=True)


if __name__ == "__main__":
    main()
