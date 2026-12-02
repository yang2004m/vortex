"""Materialize the training candidates for a date-isolated Qwen box reviewer."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from aurora_qwen.adapters import Dino, loaded
from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.geometry import iou
from aurora_qwen.storage import open_rgb
from aurora_qwen.text_prompt_experiment import configuration

from fusion_experiment import read_jsonl, write_json
from grounding_topk_gate_audit import batch_proposals
from strict_date_recheck import split_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("dino", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frames = read_frames(args.manifest)
    groups = {name: [row for row in frames.values() if row["split"] == name] for name in ("train", "val", "test")}
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "split-audit.json", split_audit(groups))
    train = groups["train"]
    path = args.output / "train-top5.jsonl"
    existing = read_jsonl(path) if path.is_file() else []
    if [row["id"] for row in existing] != [row["id"] for row in train[:len(existing)]]:
        raise ValueError("Candidate checkpoint differs from training input order")
    if len(existing) == len(train):
        print("All training candidates already available", flush=True)
        return
    cfg = configuration(args.config)
    cfg = replace(cfg, paths={**cfg.paths, "dino": args.dino})
    with loaded(lambda: Dino(cfg)) as detector, path.open("a", encoding="utf-8") as stream:
        for start in range(len(existing), len(train), 2):
            batch = train[start:start + 2]
            images = [open_rgb(row["path"]) for row in batch]
            for row, boxes in zip(batch, batch_proposals(images, detector), strict=True):
                candidates = [{**entry, "iou": max((iou(entry["box"], box) for box in row["boxes"]), default=0.0)}
                              for entry in boxes]
                item = {key: row[key] for key in ("id", "label", "date", "capture")} | {"candidates": candidates}
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            if start % 100 == 0 or start + 2 >= len(train):
                stream.flush()
                print(f"Training candidates {min(start + 2, len(train))}/{len(train)}", flush=True)


if __name__ == "__main__":
    main()
