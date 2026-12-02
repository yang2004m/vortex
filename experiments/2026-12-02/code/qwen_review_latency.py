"""Measure warmed, serial single-image stage latency of the four review methods."""

import argparse
from dataclasses import replace
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from aurora_qwen.adapters import Dino, Embedder, Instruct, loaded
from aurora_qwen.five_view_experiment import frame_score, read_frames
from aurora_qwen.joint_experiment import adapted_vectors, cleanup
from aurora_qwen.text_prompt_experiment import configuration

from fusion_experiment import read_jsonl, write_json
from grounding_topk_gate_audit import batch_proposals
from qwen_candidate_review import crop, full_image, request
from strict_date_recheck import batch_features


def timed(operation):
    torch.cuda.synchronize()
    start = perf_counter()
    result = operation()
    torch.cuda.synchronize()
    return result, 1000 * (perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("strict_run", type=Path)
    parser.add_argument("strict_results", type=Path)
    parser.add_argument("dino", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-class", type=int, default=16)
    args = parser.parse_args()
    frames = read_frames(args.manifest)
    split = [row for row in frames.values() if row["split"] == "test"]
    rng = random.Random(42)
    sample = [row for label in (0, 1) for row in rng.sample([r for r in split if r["label"] == label], args.per_class)]
    rng.shuffle(sample)
    cfg = configuration(args.config)
    cfg = replace(cfg, paths={**cfg.paths, "dino": args.dino})
    images = {row["id"]: full_image(row["path"]) for row in sample}
    costs, proposals = {}, {}
    with loaded(lambda: Dino(cfg)) as detector:
        batch_proposals([images[sample[0]["id"]]], detector)
        for row in sample:
            key = row["id"]
            (items,), elapsed = timed(lambda: batch_proposals([images[key]], detector))
            costs[key] = {"dino": elapsed}
            proposals[key] = [{"key": f"{key}:{rank}", "frame": key, "box": candidate["box"]}
                              for rank, candidate in enumerate(items, 1)]
    cleanup()
    gallery = args.strict_results / "retrieval"
    bank = read_jsonl(gallery / "text_bank.jsonl")
    with np.load(gallery / "text_bank.npz", allow_pickle=False) as cached:
        vectors = cached["embeddings"]
    masks = [np.asarray([i for i, r in enumerate(bank) if r["scale"] == "local" and r["label"] == label])
             for label in (0, 1)]
    reference = {}
    with loaded(lambda: Embedder(cfg, args.strict_run / "embedding-e2/adapter")) as model:
        def retrieve(key):
            roi = [crop(images[key], row["box"]) for row in proposals[key]]
            if not roi:
                return []
            chosen = []
            for scores in adapted_vectors(model, roi) @ vectors.T:
                indices = [group[scores[group].argmax()] for group in masks]
                indices.sort(key=lambda i: -scores[i])
                chosen.append([{"text": bank[i]["text"]} for i in indices])
            return chosen

        retrieve(sample[0]["id"])
        for row in sample:
            key = row["id"]
            reference[key], costs[key]["retrieval"] = timed(lambda: retrieve(key))
    cleanup()
    with loaded(lambda: Instruct(cfg, args.strict_run / "instruct-e2/adapter")) as model, torch.inference_mode():
        heads = {}
        for name in ("visual", "retrieval"):
            with np.load(args.output / f"{name}-head.npz", allow_pickle=False) as head:
                heads[name] = {key: head[key] for key in head.files}

        def review(key, candidates, refs, head):
            if not candidates:
                return []
            requests = [request(frames, item, reference_item) for item, reference_item in zip(candidates, refs, strict=True)]
            return [frame_score(vec, head) for vec in batch_features(model, requests)]

        options = ("visual_top1", "visual_top5", "retrieval_top5")
        for index, row in enumerate(sample):
            key = row["id"]
            proposals_this_frame = proposals[key]
            tasks = {
                "visual_top1": (proposals_this_frame[:1], [None] * min(1, len(proposals_this_frame)), heads["visual"]),
                "visual_top5": (proposals_this_frame, [None] * len(proposals_this_frame), heads["visual"]),
                "retrieval_top5": (proposals_this_frame, reference[key], heads["retrieval"]),
            }
            order = options[index % 3:] + options[:index % 3]
            for name in order:
                run = lambda: review(key, *tasks[name])
                if index == 0:
                    run()
                _, costs[key][name] = timed(run)
    stages = {"A_DINO": ("dino",), "B_Qwen_top1": ("dino", "visual_top1"),
              "C_Qwen_top5": ("dino", "visual_top5"),
              "D_Qwen_top5_retrieval": ("dino", "retrieval", "retrieval_top5")}
    measurements = {}
    for mode, used in stages.items():
        times = np.asarray([sum(cost[stage] for stage in used) for cost in costs.values()])
        measurements[mode] = {"mean_ms": float(times.mean()), "median_ms": float(np.median(times)),
                              "p95_ms": float(np.percentile(times, 95))}
    write_json(args.output / "review_latency.json", {"frames": len(sample), "gpu": torch.cuda.get_device_name(),
                                                      "warmed_stage_sums": measurements, "frame_timing_ms": costs})
    print(measurements, flush=True)


if __name__ == "__main__":
    main()
