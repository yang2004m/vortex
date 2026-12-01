"""Summarize paired epoch 5 and 6 validation outputs with unchanged predictions."""

import argparse
import json
from pathlib import Path
from statistics import mean


def read_predictions(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    return {row["id"]: row for row in rows}


def summarize(rows):
    positive = [row["iou"] if row["boxes"] else 0 for row in rows if row["label"]]
    negative = [row for row in rows if not row["label"]]
    return {"positive": len(positive), "negative": len(negative),
            "hit_iou_040": sum(iou >= 0.40 for iou in positive),
            "hit_iou_050": sum(iou >= 0.50 for iou in positive),
            "hit_iou_075": sum(iou >= 0.75 for iou in positive),
            "mean_positive_iou": mean(positive),
            "negative_box_count": sum(bool(row["boxes"]) for row in negative)}


def compare(root):
    result = {}
    for group in ("within_capture_s42", "global_image_s43"):
        result[group] = {}
        for mode in ("fixed", "dynamic"):
            first, last = [read_predictions(root / group / f"epoch-{epoch:02d}" / "inference" / f"val-{mode}.jsonl")
                           for epoch in (5, 6)]
            if first.keys() != last.keys() or any(first[key]["label"] != last[key]["label"] for key in first):
                raise ValueError(f"Unmatched validation frames in {group}/{mode}")
            result[group][mode] = {"epoch_5": summarize(first.values()), "epoch_6": summarize(last.values())}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(compare(args.runs), indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
