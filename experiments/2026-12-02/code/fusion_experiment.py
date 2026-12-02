"""Calibrate and test five-view detection decisions using frozen checkpoints."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np


GROUPS = ("within_capture_s42", "global_image_s43")
VARIANTS = ("hard_gate", "full_fusion", "cascade_fusion")


@dataclass(frozen=True)
class Policy:
    min_logit: float | None
    threshold: float
    weight: float = 1.0
    center: tuple[float, float] = (0.0, 0.0)
    scale: tuple[float, float] = (1.0, 1.0)

    def calls_dino(self, logit):
        return self.min_logit is None or logit >= self.min_logit

    def score(self, logit, detector_score):
        z_logit = (logit - self.center[0]) / self.scale[0]
        z_dino = (detector_score - self.center[1]) / self.scale[1]
        return self.weight * z_logit + (1 - self.weight) * z_dino

    def decision(self, logit, detect):
        called = self.calls_dino(logit)
        candidate = detect() if called else None
        score = self.score(logit, candidate["score"]) if candidate else None
        boxes = [candidate["box"]] if score is not None and score >= self.threshold else []
        return {"dino_called": called, "candidate": candidate, "decision_score": score, "boxes": boxes}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def calibration(val, call_budget, negative_budget):
    min_logit = None
    if call_budget is not None:
        limit = math.floor(len(val) * call_budget)
        ordered = sorted((row["logit"] for row in val), reverse=True)
        min_logit = math.nextafter(ordered[limit], math.inf)
    matrix = np.asarray([[row["logit"], row["candidate"]["score"] if row["candidate"] else 0.0]
                         for row in val], dtype=float)
    center = tuple(matrix.mean(axis=0))
    scale = tuple(matrix.std(axis=0).clip(1e-8))
    allowed_false = math.floor(sum(not row["label"] for row in val) * negative_budget)
    best = (-1, 0)
    chosen = None
    for weight in (.25, .50, .75):
        policy = Policy(min_logit, 0.0, weight, center, scale)
        by_score = {}
        for row in val:
            if not policy.calls_dino(row["logit"]) or not row["candidate"]:
                continue
            score = policy.score(row["logit"], row["candidate"]["score"])
            counts = by_score.setdefault(score, [0, 0])
            counts[0] += bool(row["label"] and row["iou"] >= .50)
            counts[1] += not row["label"]
        if not by_score:
            raise ValueError("No eligible detection candidates")
        hits = false = 0
        for score in (math.nextafter(max(by_score), math.inf), *sorted(by_score, reverse=True)):
            hit_count, false_count = by_score.get(score, (0, 0))
            hits += hit_count
            false += false_count
            if false > allowed_false:
                break
            if (hits, -false) > best:
                best = (hits, -false)
                chosen = Policy(min_logit, score, weight, center, scale)
    return chosen


def metrics(rows):
    positives = [row for row in rows if row["label"]]
    negatives = [row for row in rows if not row["label"]]
    return {
        "frames": len(rows), "positives": len(positives), "negatives": len(negatives),
        "hits": {f"{cut:.2f}": sum(row["output_iou"] >= cut for row in positives)
                 for cut in (.40, .50, .75)},
        "false_boxes": sum(bool(row["boxes"]) for row in negatives),
        "dino_image_calls": sum(row["dino_called"] for row in rows),
        "dino_view_inputs": 5 * sum(row["dino_called"] for row in rows),
    }


def replay(rows, policy):
    for row in rows:
        result = policy.decision(row["logit"], lambda: row["candidate"])
        yield {"id": row["id"], "date": row["date"], "label": row["label"],
               "logit": row["logit"], **result, "output_iou": row["iou"] if result["boxes"] else 0.0}


def calibrate(formal, output):
    report = {}
    for group in GROUPS:
        source = formal / group / "epoch-05" / "inference"
        paths = {part: source / f"{part}-fixed.jsonl" for part in ("val", "test")}
        val, test = (read_jsonl(paths[part]) for part in ("val", "test"))
        if set(row["id"] for row in val) & set(row["id"] for row in test):
            raise ValueError("Validation and test frame IDs overlap")
        old_threshold = read_json(source / "metrics.json")["threshold_logit"]
        policies = {"hard_gate": Policy(old_threshold, old_threshold),
                    "full_fusion": calibration(val, None, .05),
                    "cascade_fusion": calibration(val, .60, .05)}
        dst = output / group
        write_json(dst / "policies.json", {name: asdict(policy) for name, policy in policies.items()})
        results = {}
        for name, policy in policies.items():
            parts = {}
            for part, rows in (("val", val), ("test", test)):
                predictions = list(replay(rows, policy))
                if name == "hard_gate" and any(list(a["boxes"]) != b["boxes"]
                                               for a, b in zip(rows, predictions, strict=True)):
                    raise ValueError("The replay disagrees with the original hard gate")
                write_jsonl(dst / f"{part}-{name}.jsonl", predictions)
                parts[part] = metrics(predictions)
            results[name] = parts
        report[group] = {"source_sha256": {name: sha256(path.read_bytes()).hexdigest()
                                           for name, path in paths.items()}, "results": results}
        print(group, json.dumps({name: parts["test"] for name, parts in results.items()}), flush=True)
    write_json(output / "replay.json", {"checkpoint_epoch": 5, "prompt": "fixed",
                                      "negative_budget_val": .05, "cascade_budget_val": .60,
                                      "groups": report})


def live(formal, baseline, manifest, output, samples):
    import torch
    from torch.nn import functional as F
    from aurora_qwen.adapters import Embedder, Instruct, loaded
    from aurora_qwen.checkpoints import read_checkpoint
    from aurora_qwen.five_view_experiment import batched_detections, read_frames
    from aurora_qwen.geometry import five_views, iou
    from aurora_qwen.joint_experiment import adapted_vectors, adapter_path, cleanup
    from aurora_qwen.storage import open_rgb
    from aurora_qwen.text_prompt_experiment import FIXED, configuration, load_dino, load_head, make_request, retrieve

    cfg = configuration()
    frames = read_frames(manifest)
    report = {}
    for group in GROUPS:
        stage = formal / group / "epoch-05"
        target = output / group
        policies = {name: Policy(**cfg) for name, cfg in read_json(target / "policies.json").items()}
        candidates = read_jsonl(stage / "inference/test-fixed.jsonl")
        generator = random.Random(20261201)
        picked = [row for label in (0, 1) for row in generator.sample(
            [item for item in candidates if item["label"] == label], samples // 2)]
        generator.shuffle(picked)
        image_rows = [frames[row["id"]] for row in picked]
        images = [open_rgb(row["path"]) for row in image_rows]
        gallery = stage / "retrieval"
        entries = read_jsonl(gallery / "text_bank.jsonl")
        with np.load(gallery / "text_bank.npz", allow_pickle=False) as saved:
            vectors = saved["embeddings"]
        refs, embed_ms = [], []
        with loaded(lambda: Embedder(cfg, adapter_path(stage / "train-embedding"))) as model:
            for index in (-1, *range(len(images))):
                image, row = images[index], image_rows[index]
                torch.cuda.synchronize()
                start = perf_counter()
                views = [image.crop(view.box) for view in five_views(image.size)]
                references = retrieve(row["capture"], image.size, adapted_vectors(model, views), entries, vectors)
                torch.cuda.synchronize()
                if index >= 0:
                    refs.append(references)
                    embed_ms.append(1000 * (perf_counter() - start))
        cleanup()
        checkpoint = read_checkpoint(stage / "train-instruct").directory
        logits, instruct_ms = [], []
        with loaded(lambda: Instruct(cfg, checkpoint / "adapter")) as model, torch.inference_mode():
            head = load_head(model.model.get_base_model(), checkpoint)
            for index in (-1, *range(len(images))):
                torch.cuda.synchronize()
                start = perf_counter()
                vector = torch.as_tensor(model.frame_vector(make_request(image_rows[index], refs[index])),
                                         device=head.weight.device)
                logit = float(head(F.layer_norm(vector, vector.shape)).item())
                torch.cuda.synchronize()
                if index >= 0:
                    logits.append(logit)
                    instruct_ms.append(1000 * (perf_counter() - start))
        cleanup()
        dino_path = baseline / group / "epoch-05/train-dino"
        results = {name: [] for name in VARIANTS}
        with loaded(lambda: load_dino(cfg, dino_path)) as detector:
            batched_detections([images[-1]], detector, [FIXED])
            for index, (original, row, image, logit) in enumerate(zip(picked, image_rows, images, logits, strict=True)):
                order = (*VARIANTS[index % 3:], *VARIANTS[:index % 3])
                for name in order:
                    torch.cuda.synchronize()
                    start = perf_counter()
                    result = policies[name].decision(logit, lambda: batched_detections([image], detector, [FIXED])[0])
                    torch.cuda.synchronize()
                    decision_ms = 1000 * (perf_counter() - start)
                    output_iou = max((iou(result["boxes"][0], box) for box in row["boxes"]),
                                     default=0.0) if result["boxes"] else 0.0
                    results[name].append({"id": original["id"], "label": original["label"], "logit": logit,
                                          **result, "output_iou": output_iou, "decision_ms": decision_ms,
                                          "warm_pipeline_ms": embed_ms[index] + instruct_ms[index] + decision_ms})
                if index == 0 or (index + 1) % 16 == 0:
                    print(f"{group}: live {index + 1}/{len(images)}", flush=True)
        cleanup()
        report[group] = {}
        for name, rows in results.items():
            values = [row["warm_pipeline_ms"] for row in rows]
            report[group][name] = {**metrics(rows), "warm_pipeline_ms": {
                "mean": float(np.mean(values)), "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95))},
                "mean_decision_ms": float(np.mean([row["decision_ms"] for row in rows]))}
            write_jsonl(target / f"live-{name}.jsonl", rows)
        print(group, json.dumps(report[group]), flush=True)
    write_json(output / "live.json", {"warm_resident_stages": True, "sampling": "balanced reproducible sample",
                                     "gpu": torch.cuda.get_device_name(), "groups": report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--live", type=int, default=0, help="Even number of test images per split")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.live and (args.live < 2 or args.live % 2 or not args.baseline or not args.manifest):
        parser.error("--live needs an even positive number, --baseline and --manifest")
    calibrate(args.formal, args.output)
    if args.live:
        live(args.formal, args.baseline, args.manifest, args.output, args.live)


if __name__ == "__main__":
    main()
