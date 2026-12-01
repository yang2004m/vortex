"""扩充本地实图参考。流程：复核裁剪 → 同时刻去重 → 发布双视图卡。"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL_PACK = HERE.parent / "reference_pack_v1"
PATTERN = re.compile(r"N(\d{8}G\d{6})")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def key(row):
    return PATTERN.search(row["frame_id"]).group(1)


def candidates(existing):
    old_times = {row["timestamp_key"] for row in existing}
    rows = read_rows(ROOT / "aurora_qwen/data/development_split.jsonl")
    return [row for row in rows if row["split"] == "train" and key(row) not in old_times
            and row["regions"][0]["pre_review_hint"]["review_status"]
            in {"winding", "fold_like", "insufficient"}]


def crops(row):
    with Image.open(row["image"]) as source:
        im = source.convert("L")
    x0, y0, x1, y1 = row["regions"][0]["box"]
    dx, dy = round(0.65 * (x1 - x0)), round(0.65 * (y1 - y0))
    wide_box = [max(0, x0 - dx), max(0, y0 - dy), min(im.width, x1 + dx), min(im.height, y1 + dy)]
    return im, im.crop((x0, y0, x1, y1)), im.crop(wide_box), wide_box


def review_sheet(rows):
    """将待选案例的紧图和宽图放在同一格，标签为观测时间戳。"""
    sheet = Image.new("RGB", (1240, 131 * ((len(rows) + 3) // 4)), "#151a22")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        _, tight, wide, _ = crops(row)
        x, y = i % 4 * 310 + 9, i // 4 * 131
        stage = row["regions"][0]["pre_review_hint"]["review_status"]
        draw.text((x, y + 4), f"{key(row)}  {stage}", fill="white")
        for offset, view in ((0, tight), (132, wide)):
            up = min(1.7, 108 / max(view.size))
            view = view.resize((round(view.width * up), round(view.height * up)), Image.Resampling.LANCZOS)
            sheet.paste(view, (x + offset, y + 20))
    sheet.save(HERE / "review_contact.png")


def build(existing, rows):
    by_time = {key(row): row for row in rows}
    selections = read_rows(HERE / "image_review.jsonl")
    stamps = [item["timestamp_key"] for item in selections]
    if len(stamps) != len(set(stamps)):
        raise ValueError("存在重复的观测时间戳")
    for row in existing:
        row["files"] = {name: Path(os.path.relpath(ORIGINAL_PACK / file, HERE)).as_posix()
                        for name, file in row["files"].items()}
    cards = list(existing)
    for index, item in enumerate(selections, 1):
        row = by_time[item["timestamp_key"]]
        image, tight, wide, wide_box = crops(row)
        card_id = f"EV{index:03d}"
        output = HERE / "cases" / card_id
        output.mkdir(parents=True, exist_ok=True)
        tight.save(output / "tight.png")
        wide.save(output / "context.png")
        cards.append({
            "id": card_id, "filename": row["frame_id"], "grade": item["grade"],
            "subtype": item["subtype"], "evidence": item["evidence"],
            "counterevidence": item["counterevidence"], "context_rule": item["context_rule"],
            "timestamp_key": key(row), "date_from_filename": row["date"],
            "event_id": row["event_id"] if row.get("event_basis") == "event" else None,
            "split": "development_train_proxy", "review_status": "visual_reference_only",
            "positive_reference_candidate": item["grade"] == "strong", "confirmed_negative": False,
            "source_relative_to_workspace": Path(row["image"]).relative_to(ROOT).as_posix(),
            "source_sha256": row["sha256"], "coordinate_system": "original_xyxy_half_open",
            "tight_xyxy_px": row["regions"][0]["box"], "context_xyxy_px": wide_box,
            "original_size": list(image.size),
            "files": {"tight": f"cases/{card_id}/tight.png", "context": f"cases/{card_id}/context.png"},
        })
    write_rows(HERE / "image_cards.jsonl", cards)
    print("image cards", len(cards), "new grades", dict(Counter(row["grade"] for row in selections)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", action="store_true")
    args = parser.parse_args()
    existing = read_rows(ORIGINAL_PACK / "image_cards.jsonl")
    rows = candidates(existing)
    if args.sheet:
        review_sheet(rows)
    else:
        build(existing, rows)
