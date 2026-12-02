"""Capture distinct five-view proposals and calibrate output policies on isolated dates."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from aurora_qwen.adapters import Dino, loaded
from aurora_qwen.five_view_experiment import read_frames, select_threshold
from aurora_qwen.geometry import area, five_views, iou, pixel_box
from aurora_qwen.storage import open_rgb
from aurora_qwen.text_prompt_experiment import FIXED, configuration

from fusion_experiment import Policy, calibration, metrics, read_json, read_jsonl, replay, write_json, write_jsonl
from strict_date_recheck import paired_stats, split_audit


IOU_NMS = .65
LIMIT = 5
BUDGETS = (.01, .03, .05)


def batch_proposals(images, detector):
    view_groups = [five_views(image.size) for image in images]
    views = [view for group in view_groups for view in group]
    crops = [image.crop(view.box) for image, group in zip(images, view_groups, strict=True) for view in group]
    encoded = detector.processor(images=crops, text=[FIXED] * len(crops), padding=True,
                                 size={"shortest_edge": detector.side, "longest_edge": detector.side},
                                 return_tensors="pt").to(detector.device)
    with torch.inference_mode():
        result = detector.model(**encoded)
        scores = result.logits.float().sigmoid().amax(dim=-1).cpu().numpy()
        predicted = result.pred_boxes.float().cpu()
    centers, spans = predicted[..., :2], predicted[..., 2:]
    local = torch.cat((centers - spans / 2, centers + spans / 2), dim=-1)
    sizes = torch.tensor([(*view.size, *view.size) for view in views])
    scaled = (local * sizes[:, None, :]).numpy()
    final = []
    offset = 0
    for group in view_groups:
        view_scores = scores[offset:offset + len(group)]
        nquery = view_scores.shape[1]
        order = np.argsort(-view_scores.reshape(-1), kind="stable")
        keep = []
        for index in order:
            view_idx, query = divmod(int(index), nquery)
            score = float(view_scores[view_idx, query])
            if not np.isfinite(score):
                continue
            view = group[view_idx]
            box = pixel_box(scaled[offset + view_idx, query].tolist(), view.size)
            if not box:
                continue
            original = view.original(box)
            if any(iou(original, previous["box"]) >= IOU_NMS for previous in keep):
                continue
            keep.append({"box": original, "score": score, "view": view.id, "query": query})
            if len(keep) == LIMIT:
                break
        final.append(keep)
        offset += len(group)
    return final


def collect(split, rows, predictions, detector, output):
    destination = output / f"{split}-top5.jsonl"
    if destination.exists():
        prior = read_jsonl(destination)
        if [row["id"] for row in prior] != [row["id"] for row in rows]:
            raise ValueError("Cached top-five frames differ from the manifest")
        return prior
    start_time = perf_counter()
    records = []
    old = {row["id"]: row for row in predictions}
    for start in range(0, len(rows), 2):
        batch = rows[start:start + 2]
        images = [open_rgb(row["path"]) for row in batch]
        for row, proposals, image in zip(batch, batch_proposals(images, detector), images, strict=True):
            entries = [{**box, "iou": max((iou(box["box"], truth) for truth in row["boxes"]), default=0.0)}
                       for box in proposals]
            largest_area = max((area(truth) for truth in row["boxes"]), default=0) / (image.width * image.height)
            baseline = old[row["id"]]
            top = entries[0] if entries else None
            records.append({"id": row["id"], "label": row["label"], "date": row["date"],
                            "logit": baseline["logit"], "gt_max_area_fraction": largest_area,
                            "candidate": top, "iou": top["iou"] if top else 0.0, "candidates": entries,
                            "baseline_candidate": baseline["candidate"]})
        if start == 0 or start % 100 == 0 or start + 2 >= len(rows):
            print(f"{split} top-five {len(records)}/{len(rows)}", flush=True)
    write_jsonl(destination, records)
    print(f"{split} elapsed seconds {perf_counter() - start_time:.1f}", flush=True)
    return records


def prepare_policies(val, original):
    dino_scores = [{**row, "logit": row["candidate"]["score"] if row["candidate"] else -1.0} for row in val]
    policies = {}
    for budget in BUDGETS:
        threshold = select_threshold(val, budget)
        policies[str(budget)] = {"instruct_gate": Policy(threshold, threshold),
                                 "dino_only": Policy(None, select_threshold(dino_scores, budget), 0.0),
                                 "full_fusion": calibration(val, None, budget),
                                 "cascade_fusion": calibration(val, .60, budget)}
    return policies, Policy(original, original)


def compare_policies(val, test, policies, original, output):
    phases = {"val": val, "test": test}
    reference = {split: list(replay(rows, original)) for split, rows in phases.items()}
    base = {split: metrics(rows) for split, rows in reference.items()}
    all_stats = {}
    for budget, variants in policies.items():
        results = {split: {} for split in phases}
        for name, policy in variants.items():
            for split, rows in phases.items():
                prediction = list(replay(rows, policy))
                results[split][name] = prediction
                write_jsonl(output / f"{split}-{budget}-{name}.jsonl", prediction)
        all_stats[budget] = {split: {name: metrics(rows) for name, rows in variants.items()}
                             for split, variants in results.items()}
        all_stats[budget]["paired_test_delta_vs_dino_only"] = {
            name: paired_stats(results["test"]["dino_only"], results["test"][name])
            for name in ("instruct_gate", "full_fusion", "cascade_fusion")}
    return {"original_gate": base, "validation_budgets": all_stats}


def recall_diagnostics(rows, original):
    positives = [row for row in rows if row["label"]]
    groups = {"all": positives, "small_lt_1pct": [r for r in positives if r["gt_max_area_fraction"] < .01],
              "medium_1_to_3pct": [r for r in positives if .01 <= r["gt_max_area_fraction"] < .03],
              "large_ge_3pct": [r for r in positives if r["gt_max_area_fraction"] >= .03]}
    report = {}
    for name, group in groups.items():
        result = {"positives": len(group)}
        for cutoff in (.40, .50, .75):
            counts = {str(k): sum(any(candidate["iou"] >= cutoff for candidate in row["candidates"][:k])
                                  for row in group) for k in (1, 3, 5)}
            passed = sum(original.calls_dino(row["logit"]) and row["iou"] >= cutoff for row in group)
            result[f"iou_{cutoff:.2f}"] = {"top_k_hits": counts, "original_gate_hits": passed,
                                         "original_gate_rejected_correct_top1": counts["1"] - passed,
                                         "correct_only_at_rank_2_to_5": counts["5"] - counts["1"],
                                         "no_correct_box_in_top5": len(group) - counts["5"]}
        report[name] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("strict_results", type=Path)
    parser.add_argument("dino", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_frames(args.manifest)
    splits = {name: [row for row in frames.values() if row["split"] == name] for name in ("train", "val", "test")}
    date_audit = split_audit(splits)
    cached = {name: read_jsonl(args.strict_results / f"{name}-raw.jsonl") for name in ("val", "test")}
    for name, rows in cached.items():
        if [r["id"] for r in rows] != [r["id"] for r in splits[name]]:
            raise ValueError("Saved Instruct scores are misaligned")
    threshold = read_json(args.strict_results / "policies.json")["hard_gate"]["threshold"]
    cfg = configuration(args.config)
    cfg = replace(cfg, paths={**cfg.paths, "dino": args.dino})
    with loaded(lambda: Dino(cfg)) as detector:
        val = collect("val", splits["val"], cached["val"], detector, args.out)
        policies, original = prepare_policies(val, threshold)
        write_json(args.out / "calibrated_policies.json", {budget: {name: asdict(policy) for name, policy in v.items()}
                                                         for budget, v in policies.items()})
        print("Calibration frozen on validation dates", flush=True)
        test = collect("test", splits["test"], cached["test"], detector, args.out)
    metrics_report = compare_policies(val, test, policies, original, args.out)
    diagnostics = {name: recall_diagnostics(rows, original) for name, rows in (("val", val), ("test", test))}
    reproduction = {}
    for name, rows in (("val", val), ("test", test)):
        equal = sum(tuple((r["candidate"] or {}).get("box", ())) ==
                    tuple((r["baseline_candidate"] or {}).get("box", ())) for r in rows)
        reproduction[name] = {"same_box": equal, "total": len(rows)}
    write_json(args.out / "gate_topk_summary.json", {"split_audit": date_audit, "nms_iou": IOU_NMS,
                                                     "fixed_prompt": FIXED, "old_top1_reproduction": reproduction,
                                                     "policies": metrics_report, "topk_diagnostics": diagnostics})
    print("Completed paired gate and top-five diagnostics", flush=True)


if __name__ == "__main__":
    main()
