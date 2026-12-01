"""Auditable, development-only auroral grounding pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KIT = ROOT / "Qwen_Model_Kit"
KB = ROOT / "auroral_knowledge_base"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
DINO_DIR = HERE / "models" / f"grounding-dino-tiny-{REVISION[:8]}"
REFS = ("017", "066", "112")
CASES = ("093", "111", "011", "040", "083", "107")
FIXED = ("AV01", "AV04", "AV13")
ARMS = ("static", "fixed_cards", "retrieved_cards")
STATIC = "a localized auroral arc curling around a compact center"
KEEP = 10
RERANK = 5
THRESHOLD = 0.15
TEXT_THRESHOLD = 0.20
NMS_IOU = 0.60
DINO_SIZE = 640
MAX_NEW_TOKENS = 110
sys.path.insert(0, str(KIT / "examples"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if sys.version_info >= (3, 11) else digest_stream(file)


def digest_stream(file):
    checksum = hashlib.sha256()
    for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
        checksum.update(chunk)
    return checksum.hexdigest()


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def lookup(run):
    return read_json(run / "00_inputs" / "manifest.json")


def init_torch(seed=0):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    return torch


def prepare(run):
    import platform
    from datetime import datetime

    dest = run / "00_inputs"
    if (dest / "manifest.json").exists():
        raise RuntimeError("Choose a new output path for an independent run.")
    cards = [card for card in read_jsonl(KB / "cards.jsonl") if card["scope"] == "single_frame"]
    evidence = {row["review_id"]: row for row in read_jsonl(KB / "image_evidence.jsonl")}
    manifest = {"references": {}, "cases": {}}
    for group, keys in (("references", REFS), ("cases", CASES)):
        for key in keys:
            row = evidence[key]
            original = (KB / row["original_path"]).resolve()
            crop = (KB / row["crop_path"]).resolve()
            if digest(original) != row["source_sha256"]:
                raise ValueError(f"Original checksum mismatch: {key}")
            case_dir = dest / group / key
            case_dir.mkdir(parents=True, exist_ok=True)
            image_path = case_dir / "original.jpg"
            shutil.copyfile(original, image_path)
            row_copy = {k: row[k] for k in ("review_id", "source_filename", "source_sha256",
                                            "bbox_xyxy_px", "review_status")}
            row_copy["observation_date_from_filename"] = re.search(r"N(\d{8})G", row["source_filename"])[1]
            row_copy["image"] = image_path.relative_to(run).as_posix()
            if group == "references":
                crop_path = case_dir / "reference_crop.png"
                shutil.copyfile(crop, crop_path)
                row_copy["crop"] = crop_path.relative_to(run).as_posix()
                row_copy["crop_sha256"] = digest(crop_path)
            manifest[group][key] = row_copy
    date_groups = [{row["observation_date_from_filename"] for row in group.values()} for group in manifest.values()]
    if date_groups[0] & date_groups[1]:
        raise ValueError("Reference and demonstration dates overlap.")
    write_json(dest / "manifest.json", manifest)
    write_json(dest / "single_frame_cards.json", cards)
    write_json(dest / "settings.json", {
        "purpose": "development smoke test; cases have already contributed to knowledge-base development",
        "truth_usage": "Boxes and human review status are read by report stage only; no case crop goes to inference.",
        "references": list(REFS), "cases": list(CASES),
        "arms": {"static": STATIC, "fixed_cards": list(FIXED), "retrieved_cards": "top 3 mean cosine over refs"},
        "retrieval": {"model": "Qwen3-VL-Embedding-2B", "planned_dtype": "int8", "top_k": 3,
                      "query": "three reference crops only", "same_retrieval_context_for_all_cases": True},
        "generator": {"model": "Qwen3-VL-4B", "planned_dtype": "NF4", "do_sample": False,
                      "max_new_tokens": MAX_NEW_TOKENS, "single_phrase": True},
        "detector": {"model": "IDEA-Research/grounding-dino-tiny", "revision": REVISION,
                     "resize_short_and_long_edges": DINO_SIZE, "candidate_budget": KEEP,
                     "box_threshold_for_output": THRESHOLD, "text_threshold": TEXT_THRESHOLD,
                     "nms_iou": NMS_IOU, "inference_passes_per_case_arm": 1},
        "rerank": {"budget": RERANK, "context_fraction_each_side": 0.15, "diagnostic_only": True,
                   "score": "raw Qwen image-text cosine, no probability or score fusion"},
        "seed": 0, "python_prepare": platform.python_version(), "platform": platform.platform(),
        "local_time": datetime.now().astimezone().isoformat(), "script_sha256": digest(Path(__file__)),
        "kb_source_sha256": digest(KB / "cards.jsonl"),
    })
    print(f"Prepared {len(CASES)} cases, {len(REFS)} disjoint-date refs, {len(cards)} cards", flush=True)


def embed_rows(model, rows, chunk_size=2):
    chunks = []
    for index in range(0, len(rows), chunk_size):
        chunk = model.process(rows[index:index + chunk_size], normalize=True)
        chunks.append(chunk.detach().float().cpu().numpy())
    return np.concatenate(chunks)


def retrieve(run):
    from qwen_core import INSTRUCTION, load_embedder, peak_vram_gib
    import transformers

    torch = init_torch()
    manifest = lookup(run)
    cards = read_json(run / "00_inputs" / "single_frame_cards.json")
    dest = run / "01_retrieval"
    dest.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    model = load_embedder(int8=True)
    loaded = time.perf_counter()
    reference_vectors = embed_rows(model, [{"image": rgb(run / item["crop"]), "instruction": INSTRUCTION}
                                           for item in manifest["references"].values()], 1)
    text_vectors = embed_rows(model, [{"text": card["text_en"], "instruction": INSTRUCTION} for card in cards])
    scores = reference_vectors @ text_vectors.T
    means = scores.mean(axis=0)
    order = np.argsort(-means, kind="stable")
    np.savez_compressed(dest / "vectors_and_cosine.npz", references=reference_vectors, cards=text_vectors,
                        cosine=scores)
    ranks = [{
        "rank": rank, "card": cards[index], "mean_cosine": float(means[index]),
        "by_reference": dict(zip(manifest["references"], map(float, scores[:, index]))),
    } for rank, index in enumerate(order, 1)]
    result = {"ranked_cards": ranks, "selected_ids": [item["card"]["card_id"] for item in ranks[:3]],
              "reference_order": list(manifest["references"]), "vector_card_order": [c["card_id"] for c in cards],
              "encoder_instruction": INSTRUCTION, "load_seconds": loaded - start,
              "encode_seconds": time.perf_counter() - loaded, "peak_allocated_gib": peak_vram_gib(),
              "torch": torch.__version__, "transformers": transformers.__version__}
    write_json(dest / "ranking.json", result)
    print("Retrieval:", result["selected_ids"], flush=True)


def make_prompt(cards):
    context = "\n".join(f"{card['card_id']}: {card['text_en']}" for card in cards)
    return (
        "Inspect the whole grayscale all-sky auroral image. A local bend, bright spot, or S-shaped fold "
        "does not by itself establish a vortex. Do not assume that a vortex is present. Use only the image "
        "for claims about this frame; the following are generic reference observations, not labels.\n"
        f"{context}\n"
        "Return one compact JSON object with keys status, observation, phrase, card_ids. "
        "status must be visible_winding, uncertain, or no_clear_winding. "
        "In observation describe one visible local feature (at most 15 words). "
        "In phrase write exactly one affirmative English noun phrase (4–12 words) describing a candidate "
        "the detector should look for, even if uncertain. No coordinates, no negative phrases, no date. "
        "card_ids must be an array with at most two IDs from above. No prose outside JSON."
    )


def parse_description(answer, allowed_ids):
    start, end = answer.find("{"), answer.rfind("}")
    try:
        if start < 0 or end < start:
            raise ValueError("no JSON object")
        decoded = json.loads(answer[start:end + 1])
        if decoded["status"] not in {"visible_winding", "uncertain", "no_clear_winding"}:
            raise ValueError("invalid status")
        phrase = decoded["phrase"].strip().strip(".").strip()
        if not re.fullmatch(r"[A-Za-z][ A-Za-z'-]{8,105}", phrase) or not 4 <= len(phrase.split()) <= 12:
            raise ValueError("invalid phrase format or length")
        if re.search(r"\b(?:not|no|without)\b", phrase, flags=re.I):
            raise ValueError("negative detector phrase")
        if not isinstance(decoded["observation"], str):
            raise ValueError("invalid observation")
        card_ids = decoded["card_ids"]
        if not isinstance(card_ids, list) or len(card_ids) > 2 or any(item not in allowed_ids for item in card_ids):
            raise ValueError("invalid citation IDs")
        return {"parsed": decoded, "detector_phrase": phrase, "used_fallback": False, "parse_issue": None}
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"parsed": None, "detector_phrase": STATIC, "used_fallback": True, "parse_issue": str(exc)}


def describe(run):
    from qwen_core import answer_image, load_instruct
    import transformers

    torch = init_torch()
    cards = {card["card_id"]: card for card in read_json(run / "00_inputs" / "single_frame_cards.json")}
    selected = read_json(run / "01_retrieval" / "ranking.json")["selected_ids"]
    groups = {"fixed_cards": list(FIXED), "retrieved_cards": selected}
    dest = run / "02_descriptions"
    start = time.perf_counter()
    model, processor, quant = load_instruct()
    write_json(dest / "model.json", {"quantization": quant, "torch": torch.__version__,
                                    "transformers": transformers.__version__,
                                    "load_seconds": time.perf_counter() - start,
                                    "model_device_map": getattr(model, "hf_device_map", {})})
    for arm, card_ids in groups.items():
        context = [cards[card_id] for card_id in card_ids]
        prompt = make_prompt(context)
        prompt_tokens = len(processor.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        write_json(dest / arm / "context.json", {"cards": context, "prompt": prompt,
                                                 "prompt_text_tokens": prompt_tokens})
        for key, case in lookup(run)["cases"].items():
            target = dest / arm / f"{key}.json"
            if target.exists():
                continue
            output = answer_image(model, processor, run / case["image"], prompt, MAX_NEW_TOKENS)
            output.update(parse_description(output["answer"], card_ids))
            write_json(target, output)
            print(arm, key, output["detector_phrase"], "fallback:", output["used_fallback"], flush=True)


def iou(left, right):
    x0, y0 = max(left[0], right[0]), max(left[1], right[1])
    x1, y1 = min(left[2], right[2]), min(left[3], right[3])
    overlap = max(0, x1 - x0) * max(0, y1 - y0)
    denom = (left[2] - left[0]) * (left[3] - left[1]) + (right[2] - right[0]) * (right[3] - right[1]) - overlap
    return overlap / denom if denom > 0 else 0.0


def reduce_candidates(boxes, scores, width, height):
    boxes = boxes.copy()
    boxes[:, ::2] = np.clip(boxes[:, ::2], 0, width)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, height)
    kept = []
    for query in np.argsort(-scores, kind="stable"):
        box = boxes[query].tolist()
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if any(iou(box, item["bbox_xyxy_px"]) > NMS_IOU for item in kept):
            continue
        score = float(scores[query])
        kept.append({"rank": len(kept) + 1, "query_id": int(query), "score": score,
                     "bbox_xyxy_px": box, "above_output_threshold": score >= THRESHOLD})
        if len(kept) == KEEP:
            break
    return kept


def detect(run):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    import transformers

    torch = init_torch()
    dest = run / "03_detection"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(DINO_DIR, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_DIR, local_files_only=True,
                                                               use_safetensors=True).eval().to(device)
    write_json(dest / "model.json", {
        "device": device, "dtype": "float32", "revision": REVISION, "torch": torch.__version__,
        "transformers": transformers.__version__, "load_seconds": time.perf_counter() - start,
        "weight_sha256": digest(DINO_DIR / "model.safetensors"),
    })
    for key, case in lookup(run)["cases"].items():
        image = rgb(run / case["image"])
        width, height = image.size
        for arm in ARMS:
            target = dest / arm / key
            if (target / "boxes.json").exists():
                continue
            target.mkdir(parents=True, exist_ok=True)
            description = None if arm == "static" else read_json(run / "02_descriptions" / arm / f"{key}.json")
            phrase = STATIC if description is None else description["detector_phrase"]
            text = phrase.lower() + "."
            inputs = processor(images=image, text=text, size={"shortest_edge": DINO_SIZE, "longest_edge": DINO_SIZE},
                               return_tensors="pt").to(device)
            start = time.perf_counter()
            with torch.inference_mode():
                outputs = model(**inputs)
                logits = outputs.logits[0].float().cpu()
                coords = outputs.pred_boxes[0].float().cpu()
                scores = logits.sigmoid().amax(dim=-1).numpy()
                decoded = processor.post_process_grounded_object_detection(
                    outputs, inputs.input_ids, threshold=THRESHOLD, text_threshold=TEXT_THRESHOLD,
                    target_sizes=[(height, width)])[0]
            center, extent = coords[:, :2], coords[:, 2:]
            coords_xyxy = (torch.cat((center - extent / 2, center + extent / 2), dim=-1)
                           * torch.tensor([width, height, width, height])).numpy()
            candidates = reduce_candidates(coords_xyxy, scores, width, height)
            np.savez_compressed(target / "raw_queries.npz", logits=logits.numpy(),
                                boxes_cxcywh_norm=coords.numpy(), xyxy_original_unclipped=coords_xyxy,
                                scores=scores, input_ids=inputs.input_ids.cpu().numpy())
            write_json(target / "boxes.json", {
                "text": text, "used_fallback": False if description is None else description["used_fallback"],
                "model_tensor_shape": list(inputs.pixel_values.shape),
                "raw_queries": len(scores), "original_size_wh": [width, height],
                "all_queries_above_threshold": int((scores >= THRESHOLD).sum()),
                "official_thresholded_result": {k: v.detach().cpu().tolist() if torch.is_tensor(v) else v
                                                for k, v in decoded.items()},
                "candidates_after_nms": candidates, "seconds_with_postprocess": time.perf_counter() - start,
            })
            print(arm, key, "retained at threshold",
                  sum(item["above_output_threshold"] for item in candidates), flush=True)


def make_crop(image, box):
    import math
    x0, y0, x1, y1 = box
    pad_x, pad_y = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
    bounds = (max(0, math.floor(x0 - pad_x)), max(0, math.floor(y0 - pad_y)),
              min(image.width, math.ceil(x1 + pad_x)), min(image.height, math.ceil(y1 + pad_y)))
    return image.crop(bounds), bounds


def rerank(run):
    from qwen_core import INSTRUCTION, load_embedder, peak_vram_gib
    init_torch()
    dest = run / "04_rerank"
    start = time.perf_counter()
    model = load_embedder(int8=True)
    loaded = time.perf_counter()
    for key, case in lookup(run)["cases"].items():
        image = rgb(run / case["image"])
        for arm in ARMS:
            detection = read_json(run / "03_detection" / arm / key / "boxes.json")
            target = dest / arm / key
            if (target / "ranking.json").exists():
                continue
            target.mkdir(parents=True, exist_ok=True)
            candidates = detection["candidates_after_nms"][:RERANK]
            crops = [make_crop(image, item["bbox_xyxy_px"]) for item in candidates]
            for index, (crop, _) in enumerate(crops, 1):
                crop.save(target / f"raw_rank_{index:02}.png")
            vectors = embed_rows(model, [{"text": detection["text"], "instruction": INSTRUCTION}]
                                 + [{"image": crop, "instruction": INSTRUCTION} for crop, _ in crops])
            scores = vectors[1:] @ vectors[0]
            order = np.argsort(-scores, kind="stable")
            np.savez_compressed(target / "vectors.npz", text=vectors[0], crops=vectors[1:])
            write_json(target / "ranking.json", {
                "phrase": detection["text"], "threshold_not_applied_in_diagnostic": True,
                "ranked": [{**candidates[index], "padded_bbox_xyxy_px": list(crops[index][1]),
                            "crop": f"raw_rank_{index + 1:02}.png", "cosine": float(scores[index]),
                            "rerank_rank": rank} for rank, index in enumerate(order, 1)],
            })
            print(arm, key, "rerank complete", flush=True)
    write_json(dest / "model.json", {"model": "Qwen3-VL-Embedding-2B", "quantization": "8-bit",
                                    "load_seconds": loaded - start, "elapsed_seconds": time.perf_counter() - start,
                                    "peak_allocated_gib": peak_vram_gib()})


def report(run):
    from html import escape
    manifest = lookup(run)
    dest = run / "05_review"
    rows = []
    for key, case in manifest["cases"].items():
        image = rgb(run / case["image"])
        group = Image.new("RGB", (image.width * 4, image.height + 24), "#18202a")
        for index, arm in enumerate(("input", *ARMS)):
            panel = image.copy()
            draw = ImageDraw.Draw(panel)
            if arm == "input":
                draw.rectangle(case["bbox_xyxy_px"], outline="#54e59a", width=3)
            else:
                record = read_json(run / "03_detection" / arm / key / "boxes.json")
                cand = record["candidates_after_nms"]
                box = case["bbox_xyxy_px"]
                overlaps = [iou(item["bbox_xyxy_px"], box) for item in cand]
                thresholded = [overlap for overlap, item in zip(overlaps, cand) if item["above_output_threshold"]]
                rerank_path = run / "04_rerank" / arm / key / "ranking.json"
                re_rank = read_json(rerank_path)["ranked"] if rerank_path.is_file() else []
                rows.append({"case": key, "review_status": case["review_status"], "arm": arm,
                             "phrase": record["text"], "used_fallback": record["used_fallback"],
                             "top1_iou": overlaps[0] if overlaps else 0, "best_iou_at_5": max(overlaps[:5], default=0),
                             "best_iou_at_10": max(overlaps, default=0),
                             "n_output": len(thresholded), "best_thresholded_iou": max(thresholded, default=0),
                             "rerank_top1_iou": iou(re_rank[0]["bbox_xyxy_px"], box) if re_rank else None,
                             "top1_score": cand[0]["score"] if cand else None})
                draw.rectangle(box, outline="#54e59a", width=2)
                for rank, candidate in reversed(list(enumerate(cand[:3], 1))):
                    color = "#ffc25c" if candidate["above_output_threshold"] else "#88a7ef"
                    draw.rectangle(candidate["bbox_xyxy_px"], outline=color, width=2)
                    draw.text(tuple(candidate["bbox_xyxy_px"][:2]), str(rank), fill=color)
                if re_rank:
                    draw.rectangle(re_rank[0]["bbox_xyxy_px"], outline="#f7a0ec", width=1)
            offset = index * image.width
            group.paste(panel, (offset, 24))
            ImageDraw.Draw(group).text((offset + 7, 6), f"{key} | {arm}", fill="#ffffff")
        dest.mkdir(parents=True, exist_ok=True)
        group.save(dest / f"{key}_comparison.png")
    write_json(dest / "comparison.json", rows)
    with (dest / "comparison.tsv").open("w", encoding="utf-8-sig", newline="") as file:
        import csv
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), dialect="excel-tab")
        writer.writeheader()
        writer.writerows(rows)
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>极光定位预实验审阅</title>',
            '<style>body{font:16px system-ui;max-width:1400px;margin:28px auto;padding:0 16px;background:#111927;color:#eef2fa}'
            'a{color:#a4dbff}img{width:100%;display:block}td,th{padding:6px 12px;text-align:left}table{border-collapse:collapse}</style>',
            '<h1>极光定位预实验 · 逐图对照</h1><p>绿：人工框；黄：过阈值；蓝：未过阈值的候选；粉：重排第一。'
            '这是开发样本诊断，不是独立精度评估。</p>']
    for key, case in manifest["cases"].items():
        html.append(f'<h2>{key} · {escape(case["source_filename"])}</h2><img src="{key}_comparison.png">')
        html.append('<table><tr><th>方法</th><th>检测短语</th><th>第一框 IoU</th><th>前 10 最佳 IoU</th>'
                    '<th>过阈值框数</th><th>重排第一 IoU</th><th>详细日志</th></tr>')
        for row in (row for row in rows if row["case"] == key):
            arm = row["arm"]
            re_score = "未运行" if row["rerank_top1_iou"] is None else f'{row["rerank_top1_iou"]:.3f}'
            links = [f'<a href="../03_detection/{arm}/{key}/boxes.json">框</a>']
            if arm != "static":
                links.append(f'<a href="../02_descriptions/{arm}/{key}.json">生成</a>')
            if row["rerank_top1_iou"] is not None:
                links.append(f'<a href="../04_rerank/{arm}/{key}/ranking.json">重排</a>')
            html.append(f'<tr><td>{arm}</td><td>{escape(row["phrase"])}</td><td>{row["top1_iou"]:.3f}</td>'
                        f'<td>{row["best_iou_at_10"]:.3f}</td><td>{row["n_output"]}</td>'
                        f'<td>{re_score}</td><td>{" · ".join(links)}</td></tr>')
        html.append("</table>")
    (dest / "index.html").write_text("\n".join(html) + "\n</html>\n", encoding="utf-8")
    print("Review ready", flush=True)


def main():
    stages = {"prepare": prepare, "retrieve": retrieve, "describe": describe,
              "detect": detect, "rerank": rerank, "report": report}
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    stages[args.stage](args.out.resolve())


if __name__ == "__main__":
    main()
