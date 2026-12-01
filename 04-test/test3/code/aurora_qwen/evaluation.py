"""独立评估。流程：同帧真值匹配 → 查全、误报和 AP → 分组汇总。"""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .dataset import POSITIVE, load_splits
from .geometry import area, iou
from .storage import json_dump, json_read, jsonl_read


def average_precision(points: list[dict], total: int) -> float | None:
    """按全精度插值 PR 曲线积分，单类别、单 IoU 阈值。"""
    if total == 0:
        return None
    precision = [0.0, *(point["precision"] for point in points), 0.0]
    recall = [0.0, *(point["recall"] for point in points), 1.0]
    for index in range(len(precision) - 2, -1, -1):
        precision[index] = max(precision[index], precision[index + 1])
    return sum((recall[i + 1] - recall[i]) * precision[i + 1]
               for i in range(len(recall) - 1))


def evaluate(manifest: Path, runs: Path, partition: str, top: int, out: Path):
    if top < 1:
        raise ValueError("--top-k 必须为正。")
    all_rows = load_splits(manifest)
    rows = [row for row in all_rows if row["split"] == partition and row["complete"]]
    if not rows:
        raise ValueError(f"{partition} 划分没有完整复核帧，无法计算误报和 AP。")
    train_dates = {row["date"] for row in all_rows if row["split"] == "train"}
    labels, ranked_detections, by_frame = {}, [], []
    group_found = defaultdict(bool)
    candidate_hits = 0
    large = 0
    settings = []
    for row in rows:
        frame_id = row["frame_id"]
        folder = runs / frame_id
        run = json_read(folder / "00_manifest.json")
        result = json_read(folder / "05_result.json")
        if (run["image_sha256"] != row["sha256"] or result["image_sha256"] != row["sha256"]
                or run["frame_date"] != row["date"] or run["event_id"] != row["event_id"]):
            raise ValueError(f"{frame_id} 结果与评估清单不匹配。")
        if (partition != "train" and run["options"]["knowledge"] != "none"
                and set(run["allowed_reference_dates"] or []) != train_dates):
            raise ValueError(f"{frame_id} 的参考图未按训练日期隔离，请用 detect-batch。")
        if run["backend"] != "local":
            raise ValueError(f"{frame_id} 来源为注入后端，不能用于实测评估。")
        settings.append((run["options"], run["settings"], run["retrieval_settings"], run["model_settings"],
                         run["models"], run["checkpoints"], run["projection"]))
        regions = row["regions"]
        positive = [tuple(region["box"]) for region in regions if region["status"] == POSITIVE]
        ignore = [tuple(region["box"]) for region in regions if region["status"] == "insufficient"]
        labels[frame_id] = (positive, ignore, row["group_id"])
        merged = json_read(folder / "03_candidates.json")["merged"]
        hit = sum(any(iou(target, candidate["box"]) >= 0.5 for candidate in merged[:top])
                  for target in positive)
        candidate_hits += hit
        if positive:
            group_found.setdefault(row["group_id"], False)
        by_frame.append({"frame_id": frame_id, "target_count": len(positive),
                         "candidates_at_k": min(len(merged), top), "candidate_hits_at_k": hit,
                         "detections": len(result["detections"])})
        image_area = row["size_wh"][0] * row["size_wh"][1]
        if merged and area(merged[0]["box"]) / image_area >= 0.70:
            large += 1
        ranked_detections.extend((frame_id, detection) for detection in result["detections"])
    if any(value != settings[0] for value in settings[1:]):
        raise ValueError("同一评估目录含不同配置或权重，请分开评估各实验组。")
    ranked_detections.sort(key=lambda item: (-item[1]["priority"], item[0], item[1]["id"]))
    ground_truth = sum(len(value[0]) for value in labels.values())
    matched = defaultdict(set)
    tp = fp = ignored = 0
    points = []
    for frame_id, detection in ranked_detections:
        positive, ignore, group = labels[frame_id]
        box = detection["box"]
        unmatched = [(iou(box, target), idx) for idx, target in enumerate(positive)
                     if idx not in matched[frame_id]]
        score, idx = max(unmatched, default=(0, -1))
        if score >= 0.5:
            matched[frame_id].add(idx)
            group_found[group] = True
            tp += 1
        elif any(iou(box, target) >= 0.5 for target in ignore) and not any(
                iou(box, target) >= 0.5 for target in positive):
            ignored += 1
            continue
        else:
            fp += 1
        points.append({"threshold_priority": detection["priority"], "frame_id": frame_id,
                       "precision": tp / (tp + fp), "recall": tp / ground_truth if ground_truth else 0.0,
                       "false_positives_per_frame": fp / len(rows)})
    result = {
        "split": partition, "frames": len(rows), "targets": ground_truth, "candidate_top_k": top,
        "candidate_recall_at_k_iou50": candidate_hits / ground_truth if ground_truth else None,
        "top_candidate_covers_at_least_70_percent_frames": large,
        "ap50": average_precision(points, ground_truth), "true_positives": tp, "false_positives": fp,
        "ignored_detections": ignored, "false_positives_per_frame": fp / len(rows),
        "recall_iou50": tp / ground_truth if ground_truth else None,
        "detected_positive_groups": sum(group_found.values()), "positive_groups": len(group_found),
        "night_proxy_frames": sum(row["event_id"].startswith("night:") for row in rows),
        "ranking": "uncalibrated_candidate_priority", "precision_recall": points, "per_frame": by_frame,
    }
    json_dump(out, result)
    print(f"评估 {len(rows)} 帧，AP50={result['ap50']} → {out}")


def evaluate_retrieval(args, cfg):
    """在独立样本上比较正例/难反例的成对排序准确率，分别汇报图搜图与图搜文。"""
    from .adapters import Embedder, loaded
    from .training import _triplet_views
    rows = list(jsonl_read(args.dataset))
    if not rows or any(row.get("partition") not in {"val", "test"} for row in rows):
        raise ValueError("检索评估需要非空 val 或 test 对比样本。")
    with loaded(lambda: Embedder(cfg, args.embedding_adapter, args.projection)) as encoder:
        base, adapted = encoder.encode(_triplet_views(rows))
    curves = {}
    for label, vectors in (("base", base), ("adapted", adapted)):
        query, positive, negative = vectors.reshape(len(rows), 3, -1).transpose(1, 0, 2)
        margin = np.sum(query * (positive - negative), axis=1)
        curves[label] = {}
        for kind in sorted({row["kind"] for row in rows}):
            selection = [index for index, row in enumerate(rows) if row["kind"] == kind]
            subset = margin[selection]
            curves[label][kind] = {"count": len(selection), "pairwise_accuracy": float((subset > 0).mean()),
                                   "mean_margin": float(subset.mean())}
    json_dump(args.out, curves)
    print(f"评估 {len(rows)} 对正反例 → {args.out}")
