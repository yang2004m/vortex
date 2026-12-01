"""Recompute saved ranking and localization products without loading model weights."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

from run_pilot import (
    ARMS, RERANK, STATIC, digest, iou, make_crop, parse_description, read_json, reduce_candidates,
    write_json,
)


def verify(condition, description):
    if not condition:
        raise ValueError(description)


def audit(run):
    manifest = read_json(run / "00_inputs/manifest.json")
    settings = read_json(run / "00_inputs/settings.json")
    script = Path(__file__).with_name("run_pilot.py")
    verify(digest(script) == settings["script_sha256"], "Pilot source differs from recorded hash")
    cards = read_json(run / "00_inputs/single_frame_cards.json")
    ranking = read_json(run / "01_retrieval/ranking.json")
    with np.load(run / "01_retrieval/vectors_and_cosine.npz") as vectors:
        scores = vectors["references"] @ vectors["cards"].T
        np.testing.assert_allclose(scores, vectors["cosine"], atol=1e-6)
        order = np.argsort(-scores.mean(axis=0), kind="stable")
        verify([cards[index]["card_id"] for index in order[:3]] == ranking["selected_ids"], "Top-3 retrieval mismatch")
    for group in manifest.values():
        for row in group.values():
            verify(digest(run / row["image"]) == row["source_sha256"], "Original image checksum mismatch")
            if "crop" in row:
                verify(digest(run / row["crop"]) == row["crop_sha256"], "Reference crop checksum mismatch")
    results = {(row["case"], row["arm"]): row for row in read_json(run / "05_review/comparison.json")}
    verify(len(results) == len(manifest["cases"]) * len(ARMS), "Review table has unexpected case count")
    raw_queries, verified_crops = 0, 0
    for key, case in manifest["cases"].items():
        with Image.open(run / case["image"]) as source:
            source = source.convert("RGB")
        for arm in ARMS:
            target = run / "03_detection" / arm / key
            detection = read_json(target / "boxes.json")
            if arm == "static":
                phrase = STATIC
            else:
                context = read_json(run / "02_descriptions" / arm / "context.json")
                description = read_json(run / "02_descriptions" / arm / f"{key}.json")
                verify(description["prompt"] == context["prompt"], "Generation prompt mismatch")
                parsed = parse_description(description["answer"], [card["card_id"] for card in context["cards"]])
                verify(all(parsed[field] == description[field] for field in parsed), "Description parser mismatch")
                phrase = parsed["detector_phrase"]
            verify(detection["text"] == phrase.lower() + ".", "Detector prompt mismatch")
            with np.load(target / "raw_queries.npz") as raw:
                raw_queries += len(raw["scores"])
                boxes = raw["xyxy_original_unclipped"]
                verify(np.isfinite(boxes).all() and np.isfinite(raw["scores"]).all(), "Invalid raw boxes or scores")
                candidates = reduce_candidates(boxes, raw["scores"], *source.size)
            verify(candidates == detection["candidates_after_nms"], "NMS reconstruction mismatch")
            overlaps = [iou(item["bbox_xyxy_px"], case["bbox_xyxy_px"]) for item in candidates]
            row = results[(key, arm)]
            verify(row["top1_iou"] == overlaps[0] and row["best_iou_at_10"] == max(overlaps), "IoU mismatch")
            rerank_dir = run / "04_rerank" / arm / key
            items = read_json(rerank_dir / "ranking.json")["ranked"]
            with np.load(rerank_dir / "vectors.npz") as vectors:
                cosines = vectors["crops"] @ vectors["text"]
            verify(len(items) == min(len(candidates), RERANK), "Reranking candidate count mismatch")
            for rank, index in enumerate(np.argsort(-cosines, kind="stable"), 1):
                item = items[rank - 1]
                verify(item["rank"] == index + 1 and abs(item["cosine"] - cosines[index]) < 1e-6,
                       "Reranking score or order mismatch")
                crop, bounds = make_crop(source, item["bbox_xyxy_px"])
                verify(list(bounds) == item["padded_bbox_xyxy_px"], "Padded crop bounds mismatch")
                with Image.open(rerank_dir / item["crop"]) as saved:
                    verify(not ImageChops.difference(saved, crop).getbbox(), "Crop pixel mismatch")
                verified_crops += 1
    summary = {"status": "passed", "case_arm_pairs": len(results), "raw_queries": raw_queries,
               "verified_rerank_crops": verified_crops, "verified_input_images": sum(map(len, manifest.values()))}
    write_json(run / "05_review/audit.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    audit(parser.parse_args().run.resolve())
