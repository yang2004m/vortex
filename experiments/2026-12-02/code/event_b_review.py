"""Run the locked B checkpoint on Event and export a manual review pack."""

import argparse
from collections import Counter
import csv
from dataclasses import replace
from hashlib import sha256
from html import escape
from pathlib import Path
import re

import torch
from PIL import ImageDraw

from aurora_qwen.adapters import Dino, Instruct, loaded
from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.joint_experiment import cleanup
from aurora_qwen.storage import open_rgb
from aurora_qwen.text_prompt_experiment import FIXED, configuration
from fusion_experiment import read_json, write_json, write_jsonl
from grounding_topk_gate_audit import batch_proposals
from qwen_b_fresh_lora import scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("dino", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    images = sorted(args.event.rglob("*.png"))
    selected = read_json(args.fresh / "selected-epoch.json")
    chosen = args.fresh / f"epoch-{selected['epoch']:02d}"
    threshold = selected["metrics"][selected["validation_budget"]]["threshold"]
    summary = read_json(args.fresh / "fresh_lora_summary.json")
    dino_threshold = summary["test_results"][selected["validation_budget"]]["thresholds"]["dino"]
    cfg = configuration(args.config)
    cfg = replace(cfg, paths={**cfg.paths, "dino": args.dino})
    frames, result = {}, []
    for path in images:
        name = path.relative_to(args.event).as_posix()
        match = re.search(r"_(\d{8})_(\d{6})_", path.stem)
        if not match:
            raise ValueError(f"Observation date cannot be parsed: {name}")
        frames[name] = {"path": path, "date": match[1], "time": match[2]}
    with loaded(lambda: Dino(cfg)) as detector:
        for start in range(0, len(images), 2):
            batch = images[start:start+2]
            candidates = batch_proposals([open_rgb(path) for path in batch], detector)
            for path, boxes in zip(batch, candidates, strict=True):
                key = path.relative_to(args.event).as_posix()
                result.append({"id": key, "date": frames[key]["date"], "time": frames[key]["time"],
                               "sha256": sha256(path.read_bytes()).hexdigest(), "candidate": boxes[0] if boxes else None})
            if start == 0 or start % 60 == 0 or start + 2 >= len(images):
                print(f"Event DINO {len(result)}/{len(images)}", flush=True)
    cleanup()
    eligible = [row for row in result if row["candidate"]]
    with loaded(lambda: Instruct(cfg, chosen / "adapter")) as wrapper, torch.inference_mode():
        model = wrapper.model
        head = torch.nn.Linear(model.config.text_config.hidden_size, 1, device=model.device)
        head.load_state_dict(torch.load(chosen / "head.pt", map_location="cpu", weights_only=True))
        head.eval()
        for start in range(0, len(eligible), 8):
            batch = eligible[start:start+8]
            rows = [{"frame": row["id"], "box": row["candidate"]["box"]} for row in batch]
            logits = scores(model, wrapper.processor, cfg, head, frames, rows).cpu().tolist()
            for row, value in zip(batch, logits, strict=True):
                row["qwen_logit"] = value
            if start == 0 or start % 64 == 0 or start + 8 >= len(eligible):
                print(f"Event Qwen {min(start + 8, len(eligible))}/{len(eligible)}", flush=True)
    cleanup()
    reference = read_frames(args.split)
    known_dates = {part: {row["date"] for row in reference.values() if row["split"] == part}
                   for part in ("train", "val", "test")}
    known_sha = {row["sha256"] for row in reference.values()}
    date_counts = {}
    cards = []
    fields = ("id", "date", "time", "decision", "qwen_logit", "dino_score", "dino_only_accept",
              "x1", "y1", "x2", "y2", "candidate_x1", "candidate_y1", "candidate_x2", "candidate_y2",
              "review_label", "review_notes", "preview")
    with (args.out / "manual_review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, item in enumerate(result, 1):
            date = item["date"]
            candidate = item["candidate"]
            accepted = "qwen_logit" in item and item["qwen_logit"] >= threshold
            item["decision"] = "box" if accepted else "no_box"
            item["boxes"] = [candidate["box"]] if accepted else []
            item["dino_only_accept"] = bool(candidate and candidate["score"] >= dino_threshold)
            counts = date_counts.setdefault(date, Counter())
            counts["frames"] += 1
            counts["box"] += accepted
            counts["dino_only_accept"] += item["dino_only_accept"]
            preview = f"previews/{date}/{i:04d}_{Path(item['id']).stem}.jpg"
            item["preview"] = preview
            dest = args.out / preview
            dest.parent.mkdir(exist_ok=True, parents=True)
            image = open_rgb(frames[item["id"]]["path"])
            if accepted:
                drawing = ImageDraw.Draw(image)
                box = candidate["box"]
                drawing.rectangle(box, outline=(255, 183, 42), width=max(3, min(image.size) // 160))
            image.save(dest, "JPEG", quality=94, subsampling=0)
            coords = candidate["box"] if candidate else [""] * 4
            writer.writerow({key: item[key] for key in ("id", "date", "time", "decision", "preview")} |
                            {"qwen_logit": item.get("qwen_logit", ""), "dino_score": candidate["score"] if candidate else "",
                             "dino_only_accept": item["dino_only_accept"]} |
                            dict(zip(("x1", "y1", "x2", "y2"), coords if accepted else [""] * 4, strict=True)) |
                            dict(zip(("candidate_x1", "candidate_y1", "candidate_x2", "candidate_y2"), coords, strict=True)))
            label = f"{date} {item['time']} · {'出框' if accepted else '无框'}"
            cards.append((date, f"<figure data-status='{item['decision']}'><a href='{escape(preview)}'>"
                                f"<img loading='lazy' src='{escape(preview)}' alt='{escape(label)}'></a>"
                                f"<figcaption>{escape(label)}<br>{escape(item['id'])}</figcaption></figure>"))
    body = []
    for date, counts in date_counts.items():
        body.append(f"<h2>{date} · 出框 {counts['box']}/{counts['frames']}</h2><div class='grid'>")
        body.extend(markup for day, markup in cards if day == date)
        body.append("</div>")
    page = """<!DOCTYPE html><html lang="zh"><meta charset="UTF-8"><title>Event 人工复核</title>
<style>body{font:16px system-ui;padding:2rem;background:#10161d;color:#eff4fa}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}figure{margin:0;padding:8px;background:#202a35;overflow-wrap:anywhere}img{display:block;width:100%;aspect-ratio:1;object-fit:contain;background:#080b11}figcaption{font-size:13px}button{margin-right:8px;padding:6px 10px}</style>
<h1>Event 人工复核</h1><p>点击图片查看原分辨率预览。黄色框为模型最终保留框。人工标签填写在 manual_review.csv。</p>
<button onclick="f('')">全部</button><button onclick="f('box')">出框</button><button onclick="f('no_box')">无框</button>
<script>function f(s){document.querySelectorAll('figure').forEach(e=>e.hidden=!!s&&e.dataset.status!==s)}</script>"""
    (args.out / "review.html").write_text(page + "".join(body) + "</html>", encoding="utf-8")
    write_jsonl(args.out / "predictions.jsonl", result)
    event_dates = set(date_counts)
    info = {"frames": len(result), "event_dates": sorted(event_dates), "by_date": date_counts,
            "accepted": sum(r["decision"] == "box" for r in result),
            "dino_only_accepted": sum(r["dino_only_accept"] for r in result),
            "date_overlap": {name: sorted(event_dates & dates) for name, dates in known_dates.items()},
            "exact_image_sha_overlap": sum(row["sha256"] in known_sha for row in result),
            "epoch": selected["epoch"], "qwen_threshold": threshold, "dino_threshold": dino_threshold,
            "dino_prompt": FIXED, "event_manual_ground_truth_available": False}
    write_json(args.out / "summary.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    main()
