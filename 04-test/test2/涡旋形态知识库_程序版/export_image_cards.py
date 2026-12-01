"""按人工复核选出的案例导出项目图像卡。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

from PIL import Image


ROOT = Path(__file__).resolve().parent
GRADE_STATUS = {"strong": "supports_vortex", "contrast": "other_shape"}


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def selected_regions(reviews_path):
    seen = set()
    for frame in read_rows(reviews_path):
        for region in frame["regions"]:
            grade = region.get("reference_grade")
            if grade is None:
                continue
            case_id = region["case_id"]
            if not re.fullmatch(r"M[0-9]+", case_id) or case_id in seen:
                raise ValueError(f"参考图号无效或重复：{case_id}")
            if grade not in GRADE_STATUS or region["status"] != GRADE_STATUS[grade]:
                raise ValueError(f"{case_id} 的参考等级与复核状态不匹配。")
            evidence = region.get("evidence", "")
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError(f"{case_id} 缺少复核证据。")
            seen.add(case_id)
            yield frame, region


def write_card(draft, reviews_path, frame, region, index):
    case_id = region["case_id"]
    original = (reviews_path.parent / frame["image"]).resolve()
    row = index[case_id]
    if row["frame_id"] != frame["frame_id"]:
        raise ValueError(f"{case_id} 与原始帧的对应关系已变化。")
    if sha256(original.read_bytes()).hexdigest() != frame["sha256"]:
        raise ValueError(f"{case_id} 的原图哈希与复核清单不符。")
    tight = f"cards/{case_id}_tight.png"
    context = f"cards/{case_id}_context.png"
    with Image.open(original) as image:
        box = region["box"]
        x0, y0, x1, y1 = box
        width, height = image.size
        if (any(type(value) is not int for value in box)
                or not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)):
            raise ValueError(f"{case_id} 的框不在原图范围内。")
        if box == row["box"]:
            copyfile(ROOT / row["crop"], draft / tight)
            context_box = row["context_box"]
        else:
            image.crop(box).save(draft / tight)
            dx, dy = round(0.65 * (x1 - x0)), round(0.65 * (y1 - y0))
            context_box = [max(0, x0 - dx), max(0, y0 - dy), min(width, x1 + dx), min(height, y1 + dy)]
        image.crop(context_box).save(draft / context)
    return {
        "id": case_id,
        "filename": frame["source_filename"],
        "grade": region["reference_grade"],
        "subtype": region.get("morphology", ""),
        "evidence": region["evidence"].strip(),
        "counterevidence": region.get("counterevidence", ""),
        "context_rule": region.get("context_rule", ""),
        "date_from_filename": frame["date"],
        "event_id": frame.get("event_id"),
        "source_sha256": frame["sha256"],
        "tight_xyxy_px": box,
        "context_xyxy_px": context_box,
        "files": {"tight": tight, "context": context},
    }


def export(reviews_path, output):
    if output.exists():
        raise FileExistsError(f"导出目录已存在：{output}")
    selected = list(selected_regions(reviews_path))
    if not selected:
        raise ValueError("清单中还没有人工指定 reference_grade 的已复核参考图。")
    index = {row["case_id"]: row for row in read_rows(ROOT / "regions.jsonl")}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="image-cards-", dir=output.parent) as temporary:
        draft = Path(temporary) / "export"
        (draft / "cards").mkdir(parents=True)
        with (draft / "image_cards.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
            for frame, region in selected:
                card = write_card(draft, reviews_path, frame, region, index)
                handle.write(json.dumps(card, ensure_ascii=False) + "\n")
        draft.rename(output)
    return len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, default=ROOT / "reviews.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = export(args.reviews.resolve(), args.out.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"已导出 {count} 条参考卡至 {args.out}")


if __name__ == "__main__":
    main()
