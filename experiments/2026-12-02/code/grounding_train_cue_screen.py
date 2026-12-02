"""Screen one truthful cue against fixed DINO prompts without accessing formal val/test predictions."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import random

from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.text_prompt_experiment import FIXED, configuration

from fusion_experiment import read_jsonl, write_json, write_jsonl
from grounding_alignment import target_text
from grounding_prompt_controls import CUES, STEM, annotation_text, compare, infer, summarize


def sample_train(frames, annotations):
    rng = random.Random(20261202)
    choices = [r for r in frames.values() if r["split"] == "train" and r["label"] and annotations.get(r["id"])]
    rng.shuffle(choices)
    captures = {}
    for row in choices:
        captures.setdefault(row["capture"], row)
    dates = sorted({row["date"] for row in captures.values()})
    rng.shuffle(dates)
    check_dates = set(dates[:len(dates) // 3])
    rows = {"fit": [], "check": []}
    for row in captures.values():
        part = "check" if row["date"] in check_dates else "fit"
        description = target_text(annotations[row["id"]])
        rows[part].append({key: row[key] for key in ("id", "label", "date")}
                          | {"gate": True, "eligible": [cue for cue in CUES if cue in description]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("dino", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    frames = read_frames(args.manifest)
    annotations = {row["frame_id"]: annotation_text(row) for row in read_jsonl(args.manifest)
                   if row["frame_id"] in frames and frames[row["frame_id"]]["split"] == "train"
                   and frames[row["frame_id"]]["label"]}
    groups = sample_train(frames, annotations)
    ordered = [*groups["fit"], *groups["check"]]
    candidates = {"generic": FIXED, **{cue: STEM + cue + "." for cue in CUES}}
    cfg = configuration(args.config)
    cfg = replace(cfg, paths={**cfg.paths, "dino": args.dino})
    predictions, _ = infer(cfg, ordered, frames, {name: [prompt] * len(ordered) for name, prompt in candidates.items()})
    by_prompt = {name: {row["id"]: row for row in values} for name, values in predictions.items()}
    fit = groups["fit"]
    best = max(candidates, key=lambda name: sum(by_prompt[name][row["id"]]["iou"] >= .5 for row in fit))
    stats = {}
    for cue in CUES:
        supporting = [row for row in fit if cue in row["eligible"]]
        diff = [int(by_prompt[cue][row["id"]]["iou"] >= .5)
                - int(by_prompt[best][row["id"]]["iou"] >= .5) for row in supporting]
        stats[cue] = {"training_support": len(diff), "mean_gain_vs_best_fixed": sum(diff) / max(len(diff), 1)}
    useful = {name: value["mean_gain_vs_best_fixed"] for name, value in stats.items()
              if value["training_support"] >= 10 and value["mean_gain_vs_best_fixed"] > 0}
    reports = {}
    for part, rows in groups.items():
        outputs = {name: [values[row["id"]] for row in rows] for name, values in by_prompt.items()}
        chosen = [max((cue for cue in row["eligible"] if cue in useful), key=useful.__getitem__, default=best)
                  for row in rows]
        outputs["annotation_selected"] = [by_prompt[name][row["id"]] for name, row in zip(chosen, rows, strict=True)]
        outputs["label_aware_upper_bound"] = [
            max((by_prompt[name][row["id"]] for name in (best, *row["eligible"])), key=lambda data: data["iou"])
            for row in rows]
        summaries = {name: summarize(values) for name, values in outputs.items()}
        for item in summaries.values():
            item.pop("prompt_counts")
        reports[part] = {"dates": len({row["date"] for row in rows}), "results": summaries,
                         "chosen_cues": Counter(chosen), "paired_annotation_vs_best":
                         compare(outputs[best], outputs["annotation_selected"])}
        for name, values in outputs.items():
            if name in ("annotation_selected", "label_aware_upper_bound"):
                write_json(args.out / "selected" / f"{part}-{name}.json", values)
    gain = reports["check"]["paired_annotation_vs_best"]
    report = {"fit_best_prompt": best, "cue_fit_lookup": stats, "internal_partitions": reports,
              "advance_to_prompt_sft": gain["date_bootstrap_95pct_pp"][0] > 0,
              "prompt_candidates": candidates, "check_class": "positive", "uses_formal_validation_or_test": False}
    write_json(args.out / "cue_screen.json", report)
    for name, data in reports.items():
        print(name, {key: item["hits_iou50"] for key, item in data["results"].items()}, flush=True)
    print("advance_to_prompt_sft", report["advance_to_prompt_sft"], flush=True)


if __name__ == "__main__":
    main()
