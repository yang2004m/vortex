"""把原始人工正负标注转成训练数据准备入口。"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import WORKSPACE
from .geometry import pixel_box
from .raw_views import donor_dimensions, sample_crop, shape_caption
from .storage import json_read, jsonl_dump, jsonl_read, observation_date, open_rgb


def shape_hints(requested):
    directory = requested or WORKSPACE / "auroral_knowledge_base" / "manual_shape_kb"
    if requested is None and not directory.is_dir():
        return {}
    taxonomy = json_read(directory / "taxonomy.json")["primary_shapes"]
    reviewed_path = directory / "morphology_references.jsonl"
    reviewed = {r["case_id"]: r for r in jsonl_read(reviewed_path)} if reviewed_path.is_file() else {}
    hints = {}
    for row in jsonl_read(directory / "regions.jsonl"):
        family = taxonomy[row["type_code"]]["family"]
        reference = reviewed.get(row["case_id"])
        caption = ""
        if reference and reference["box"] == row["box"] and reference["crop_sha256"] == row["crop_sha256"]:
            caption = reference["observation_zh"].strip()
        key = (row["sha256"], tuple(row["box"]))
        hint = ("" if family == "unclear" else family, caption)
        if key in hints and hints[key] != hint:
            raise ValueError(f"同一原图和框的知识库记录冲突：{row['case_id']}")
        hints[key] = hint
    return hints


def manual_frame(path):
    source = json_read(path)
    boxes = [region["bbox_xyxy_px"] for region in source["regions"]]
    if any(region["label"] != "auroral_vortex" for region in source["regions"]):
        raise ValueError(f"原始记录中有未识别的框标签：{path}")
    label = source.get("classification")
    if label is None and source.get("schema_version") == 1 and boxes:
        label = "auroral_vortex"
    if label not in ("auroral_vortex", "non_vortex") or bool(boxes) != (label == "auroral_vortex"):
        raise ValueError(f"原图正负标签或人工框不明确：{path}")
    date = observation_date(source["source_filename"])
    if date is None:
        raise ValueError(f"无法从文件名解析拍摄日期：{path}")
    image_path = (path.parent / source["original_path"]).resolve()
    if not image_path.is_relative_to(path.parent.resolve()) or not image_path.is_file():
        raise ValueError(f"原图路径无效：{image_path}")
    size = [source["width"], source["height"]]
    if any(not isinstance(box, list) or any(type(value) is not int for value in box)
           or pixel_box(box, tuple(size)) != tuple(box) for box in boxes):
        raise ValueError(f"原始人工框越界或坐标无效：{path}")
    complete = source.get("complete", False)
    if type(complete) is not bool:
        raise ValueError(f"无法识别整帧完整标记：{path}")
    return {
        "frame_id": source["image_id"], "image": str(image_path), "date": date, "event_id": None,
        "sha256": source["source_sha256"], "size_wh": size, "complete": complete,
        "source_annotation": str(path.resolve()), "source_filename": source["source_filename"],
        "source_user_is_vortex": label == "auroral_vortex",
    }, boxes


def make_review(frame, boxes, hints, dimensions, seed):
    image = open_rgb(Path(frame["image"]))
    if list(image.size) != frame["size_wh"]:
        raise ValueError(f"原图尺寸与人工标注不符：{frame['frame_id']}")
    regions, candidates = [], []
    for box in boxes:
        family, caption = hints.get((frame["sha256"], tuple(box)), ("untyped_vortex", ""))
        source = "original_visual_review"
        if not caption:
            _, caption = shape_caption(np.asarray(image.crop(box).convert("L")))
            source = "shape_analysis"
        regions.append({
            "box": box, "status": "supports_vortex", "morphology": family,
            "evidence": caption, "caption_source": source, "label_source": "original_user_manual",
            "label_scope": "manual_region",
        })
    if not boxes:
        box, quality, flags = sample_crop(image, frame["frame_id"], dimensions, seed)
        _, caption = shape_caption(np.asarray(image.crop(box).convert("L")))
        candidates.append({
            "box": box, "status": "other_shape", "morphology": "", "evidence": caption,
            "caption_source": "shape_analysis", "label_source": "original_user_manual",
            "label_scope": "manual_frame", "quality": quality, "quality_flags": flags,
        })
    return {**frame, "regions": regions, "candidate_reviews": candidates}


def import_manual_labels(annotations: Path, out: Path, shape_kb: Path | None, seed: int, *, workers: int = 6):
    if out.exists():
        raise FileExistsError(out)
    files = sorted(annotations.glob("*/annotation.json"))
    if not files:
        raise ValueError(f"未找到以原图为单位保存的人工标注：{annotations}")
    sources = [manual_frame(path) for path in files]
    if len({frame["frame_id"] for frame, _ in sources}) != len(sources):
        raise ValueError("人工标注含重复原图编号。")
    donors = [{"box": box} for _, boxes in sources for box in boxes]
    if not donors:
        raise ValueError("缺少人工涡旋框，无法据此为非涡旋帧选取裁图尺寸。")
    hints = shape_hints(shape_kb)
    dimensions = donor_dimensions(donors)
    if not len(dimensions):
        dimensions = np.array([(box[2] - box[0], box[3] - box[1]) for row in donors
                               for box in [row["box"]]])
    print(f"读取到 {len(sources)} 份人工标注，开始生成裁框说明。", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = []
        for row in pool.map(lambda item: make_review(*item, hints, dimensions, seed), sources):
            rows.append(row)
            if len(rows) % 1000 == 0:
                print(f"已处理 {len(rows)}/{len(sources)} 帧。", flush=True)
    jsonl_dump(out, rows)
    counts = Counter(box["status"] for row in rows for key in ("regions", "candidate_reviews") for box in row[key])
    print(f"导入 {len(rows)} 帧，人工正负标签 {dict(counts)} → {out}")
