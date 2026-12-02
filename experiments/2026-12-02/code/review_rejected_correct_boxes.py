"""Audit test frames rejected by Qwen even though the DINO Top-1 overlaps a true box."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image


def load(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f]


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def contextual(box, dims):
    x1, y1, x2, y2 = box
    w, h = dims
    dx, dy = round(.2 * (x2 - x1)), round(.2 * (y2 - y1))
    return max(0, x1-dx), max(0, y1-dy), min(w, x2+dx), min(h, y2+dy)


def contact_sheets(rows, destination, skill):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patches

    sys.path.insert(0, str(skill / "scripts"))
    from visual_qa import audit_layout

    rows = sorted(rows, key=lambda row: (row["date"], row["id"]))
    legend = [patches.Patch(facecolor="#e69f00", label="DINO Top-1, rejected by Qwen"),
              patches.Patch(facecolor="#56b4e9", label="Manual box (dashed)")]
    issues_by_sheet = {}
    for start in range(0, len(rows), 25):
        page = rows[start:start+25]
        nrows = (len(page) + 4) // 5
        height = .7 + 2 * nrows
        fig, axes = plt.subplots(nrows, 5, figsize=(11, height), facecolor="#fff", squeeze=False)
        fig.subplots_adjust(top=1-.99/height, bottom=.20/height, left=.035, right=.965, wspace=.10, hspace=.22)
        fig.suptitle(f"Rejected correct Top-1 boxes   {start+1}–{start+len(page)} / {len(rows)}",
                     y=1-.14/height, fontsize=16)
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, 1-.44/height), ncol=2, frameon=False)
        for index, ax in enumerate(axes.flat):
            ax.set_axis_off()
            if index >= len(page):
                continue
            row = page[index]
            with Image.open(row["image"]) as image:
                ax.imshow(np.asarray(image.convert("RGB")))
            for box, color, style in ((row["candidate_box"], "#e69f00", "-"), (row["matched_gt"], "#56b4e9", "--")):
                ax.add_patch(patches.Rectangle(box[:2], box[2]-box[0], box[3]-box[1],
                               fill=False, linewidth=1.6, edgecolor=color, linestyle=style))
            ax.set_title(f"{start+index+1:03d}  {row['capture_time']}  IoU {row['iou']:.2f}"
                         f"\nmargin {row['threshold_margin']:+.2f}", fontsize=8, pad=3)
        path = destination / f"audit-{start//25+1:02d}.png"
        fig.savefig(path, dpi=145)
        issues_by_sheet[path.name] = [str(item) for item in audit_layout(fig)]
        plt.close(fig)
    (destination / "layout_audit.json").write_text(json.dumps(issues_by_sheet, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("skill", type=Path)
    p.add_argument("geometry_code", type=Path)
    args = p.parse_args()
    root = args.source
    sys.path.insert(0, str(args.geometry_code))
    from aurora_qwen.geometry import five_views

    loops = root / "极光系统瓶颈诊断_20261201"
    fresh = loops / "b-fresh-lora-20261202"
    target = loops / "fresh-b-rejected-audit-20261202"
    target.mkdir(exist_ok=True)
    meta = {row["frame_id"]: row for row in load(root / "data_last/split.jsonl")}
    candidates = {row["id"]: row for row in load(loops / "gate-topk-20261202/test-top5.jsonl")}
    decisions = load(fresh / "test-0.05-B_fresh_LoRA.jsonl")
    summary = json.loads((fresh / "selected-epoch.json").read_text(encoding="utf-8"))
    cutoff = summary["metrics"]["0.05"]["threshold"]
    audited = []
    by_day = defaultdict(Counter)
    for row in decisions:
        rid = row["id"]
        src = candidates[rid]
        if not row["label"] or src["iou"] < .50:
            continue
        datum = meta[rid]
        candidate = src["candidate"]["box"]
        gt = [region for region in datum["regions"] if region["status"] == "supports_vortex"]
        matched = max(gt, key=lambda region: overlap(region["box"], candidate) /
                      (area(region["box"]) + area(candidate) - overlap(region["box"], candidate)))
        truth = matched["box"]
        size = datum["size_wh"]
        tile = next(x.box for x in five_views(tuple(size)) if x.id == src["candidate"]["view"])
        roi = contextual(candidate, size)
        rel_area = area(truth)/(size[0]*size[1])
        text = matched.get("caption_zh", "") + " " + str(matched.get("shape_observation", ""))
        by_day[src["date"]]["correct_top1"] += 1
        by_day[src["date"]]["rejected"] += not row["boxes"]
        time = re.search(r"(\d{8})G(\d{6})", rid)
        audited.append({"id": rid, "date": src["date"], "capture_time": time[2] if time else rid[:10],
                        "rejected": not row["boxes"], "qwen_logit": row["logit"], "threshold_margin": row["logit"]-cutoff,
                        "iou": src["iou"], "gt_area_fraction": rel_area,
                        "area_band": "lt_1pct" if rel_area < .01 else ("1_to_3pct" if rel_area < .03 else "ge_3pct"),
                        "view": src["candidate"]["view"], "morphology": matched.get("morphology") or "unclassified",
                        "gt_truncated_by_winning_view": overlap(tile, truth) < area(truth),
                        "gt_truncated_by_qwen_context": overlap(roi, truth) < area(truth),
                        "gt_fraction_in_qwen_context": overlap(roi, truth) / area(truth),
                        "text_mentions_unclear_or_occluded": bool(re.search(r"看不清|难判|看不准|不清楚|看不出|模糊|被.{0,6}盖住|饱和|遮住|辨不清", text)),
                        "description": matched.get("caption_zh") or "", "candidate_box": candidate, "matched_gt": truth,
                        "image": str(root / "data_last" / datum["image"])})
    missed = [row for row in audited if row["rejected"]]
    if (len(audited), len(missed)) != (312,130):
        raise ValueError("This audit requires the locked 312 correct DINO proposals and 130 rejects")
    stats = {}
    for key in ("area_band", "view", "morphology", "gt_truncated_by_winning_view",
                "gt_truncated_by_qwen_context", "text_mentions_unclear_or_occluded"):
        groups = defaultdict(Counter)
        for row in audited:
            group = groups[str(row[key])]
            group["correct_top1"] += 1
            group["rejected"] += row["rejected"]
        stats[key] = groups
    negatives = [r for r in decisions if not r["label"]]
    threshold_check = [{"lower_by": delta,
                        "recover_correct": sum(r["threshold_margin"] >= -delta for r in missed),
                        "extra_background_boxes": sum(cutoff-delta <= r["logit"] < cutoff for r in negatives)}
                       for delta in (.1, .25, .5, 1.)]
    by_capture, variants = defaultdict(Counter), defaultdict(Counter)
    for row in audited:
        capture = re.search(r"N\d{8}G\d{6}", row["id"])
        if capture:
            by_capture[capture[0]][row["rejected"]] += 1
            variant = row["id"][:capture.start()].strip("_") or "unprefixed"
            variants[variant]["correct_top1"] += 1
            variants[variant]["rejected"] += row["rejected"]
    result = {"correct_top1": len(audited), "rejected": len(missed), "retained": 182, "threshold": cutoff,
              "rejected_iou_gte_075": sum(row["iou"] >= .75 for row in missed),
              "median_iou_rejected": float(np.median([row["iou"] for row in missed])),
              "median_iou_retained": float(np.median([row["iou"] for row in audited if not row["rejected"]])),
              "median_margin_rejected": float(np.median([row["threshold_margin"] for row in missed])),
              "groups": stats, "date_counts": by_day, "threshold_check": threshold_check,
              "capture_groups": len(by_capture), "capture_groups_with_rejection": sum(v[True] > 0 for v in by_capture.values()),
              "capture_groups_with_mixed_decisions": sum(v[True] > 0 and v[False] > 0 for v in by_capture.values()),
              "version_counts": variants}
    (target / "audit_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (target / "all_correct_top1.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audited[0]))
        writer.writeheader()
        writer.writerows(audited)
    contact_sheets(missed, target, args.skill)


if __name__ == "__main__":
    main()
