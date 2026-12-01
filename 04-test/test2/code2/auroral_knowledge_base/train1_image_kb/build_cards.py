"""Export local image evidence with original, context, and tight crops."""
import csv
import hashlib
import json
import math
from collections import Counter
from html import escape
from pathlib import Path
from shutil import copyfile

from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
TRAIN = HERE.parents[1] / "Aurora-tscam调整后" / "train" / "1"
VAL = TRAIN.parent.parent / "val" / "1"
GRADES = {
    "strong": "旋绕形态证据强",
    "candidate": "回卷候选，尚不确定",
    "contrast": "折返或邻弧对照",
    "insufficient": "图像证据不足",
    "artifact": "局部干扰对照",
}
TRACES = {
    "T01": [(263, 246), (249, 258), (232, 272), (215, 275), (207, 266), (213, 256), (223, 249)],
    "T02": [(305, 250), (279, 257), (253, 255), (236, 241), (224, 218), (231, 203)],
    "T03": [(235, 235), (252, 228), (273, 224), (291, 224), (301, 227), (294, 234), (279, 239), (269, 241)],
}


def context_box(box, size):
    left, top, right, bottom = box
    width, height = size
    radius = 1.15 * max(right - left, bottom - top)
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    return (max(0, math.floor(center_x - radius)), max(0, math.floor(center_y - radius)),
            min(width, math.ceil(center_x + radius)), min(height, math.ceil(center_y + radius)))


def timestamp_key(filename):
    return filename.split("N", 1)[1].removesuffix(".jpg")


def export_case(row, val_names):
    original = TRAIN / row["filename"]
    box = tuple(map(int, row["bbox"].split(",")))
    folder = HERE / "cases" / row["id"]
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(original) as source:
        frame = source.copy()
    left, top, right, bottom = box
    if not (0 <= left < right <= frame.width and 0 <= top < bottom <= frame.height):
        raise ValueError(f"Invalid crop {box}: {row['filename']}")
    wide = context_box(box, frame.size)
    copyfile(original, folder / "original.jpg")
    frame.crop(box).save(folder / "tight.png")
    frame.crop(wide).save(folder / "context.png")
    boxed = frame.convert("RGB")
    draw = ImageDraw.Draw(boxed)
    draw.rectangle((wide[0], wide[1], wide[2] - 1, wide[3] - 1), outline="#67c5ed", width=2)
    draw.rectangle((left, top, right - 1, bottom - 1), outline="#ffae62", width=2)
    boxed.save(folder / "original_boxed.png")
    points = TRACES.get(row["id"], [])
    if points:
        zoom = 4
        trace = frame.crop(box).convert("RGB").resize(((right-left)*zoom, (bottom-top)*zoom),
                                                       Image.Resampling.NEAREST)
        path = [((x - left) * zoom, (y - top) * zoom) for x, y in points]
        draw = ImageDraw.Draw(trace)
        draw.line(path, fill="#5be8df", width=3)
        for index, (px, py) in enumerate(path, 1):
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill="#ffd381")
            draw.text((px + 3, py - 12), str(index), fill="#ffe2a0", stroke_width=1, stroke_fill="#171b20")
        trace.save(folder / "trace_guide.png")
    return {
        **{key: row[key] for key in ("id", "filename", "grade", "evidence", "counterevidence", "context_rule")},
        "source_split": "train/1",
        "source_relative_to_workspace": original.relative_to(HERE.parents[1]).as_posix(),
        "contact_sheet_index": int(row["sheet"]),
        "source_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
        "file_timestamp_key": timestamp_key(row["filename"]),
        "same_timestamp_in_val1_by_filename": timestamp_key(row["filename"]) in val_names,
        "bbox_xyxy_px": box, "context_xyxy_px": wide, "image_size": frame.size,
        "coordinate_system": "original_image_xyxy_half_open",
        "trace_xy_px": points,
        "trace_kind": "manual_visual_guide_not_measured_motion" if points else None,
        "use_as_positive_reference_candidate": row["grade"] == "strong",
        "use_as_confirmed_negative": False,
        "images": {name: f"cases/{row['id']}/{path}" for name, path in
                   (("original", "original.jpg"), ("boxed", "original_boxed.png"),
                    ("tight", "tight.png"), ("context", "context.png"),
                    *((("trace", "trace_guide.png"),) if points else ()))},
    }


def render_gallery(records):
    images = {"boxed": "整图：橙框为局部，蓝框为上下文",
              "context": "宽裁剪：沿主弧看前后连接",
              "tight": "紧裁剪：核对局部转折",
              "trace": "人工读图导线：不是等离子体运动"}
    parts = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>train/1 整图与局部判读</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{background:#151b24;color:#efeff5;font:16px/1.65 system-ui,sans-serif;
     max-width:1320px;margin:auto;padding:30px 16px}
a{color:#a9dfff}article{background:#202a37;padding:20px;margin:20px 0;border-radius:9px}
.strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:9px}
figure{margin:0;background:#121820;padding:8px}figure img{display:block;width:100%;height:225px;object-fit:contain}
figcaption{font-size:13px;color:#d7e1e9;padding-top:7px}
h2{font-size:20px;margin:0 0 10px}.grade{color:#ffce9a}
</style>
<h1>从整图到局部：15 个训练图像案例</h1>
<p>选取自 train/1 整图输入；仅“证据强”作为目视正向参考候选。折返、干扰和证据不足不等于整帧负样本。现有 val/1 与训练图按文件名存在同时间戳版本重合，不可直接用作盲测。</p>
<p><a href="same_timestamp_styles.jpg">看三组同时间戳输入版本对照</a> · <a href="README.md">成像风格与使用须知</a></p>
"""]
    for case in records:
        title = f"{case['id']} · {case['filename']}"
        figures = "".join(f'<figure><a href="{case["images"][key]}"><img loading="lazy" '
                          f'src="{case["images"][key]}" alt="{label}"></a><figcaption>{label}</figcaption></figure>'
                          for key, label in images.items() if key in case["images"])
        overlap = " · val/1 有同时间戳版本，需同组隔离" if case["same_timestamp_in_val1_by_filename"] else ""
        parts.append(f'<article id="{case["id"]}"><h2>{escape(title)}'
                     f' · <span class="grade">{GRADES[case["grade"]]}</span></h2>'
                     f'<div class="strip">{figures}</div>'
                     f'<p><b>看见了什么：</b>{escape(case["evidence"])}</p>'
                     f'<p><b>为什么不直接确认：</b>{escape(case["counterevidence"])}</p>'
                     f'<p><b>周边怎么用：</b>{escape(case["context_rule"])}</p>'
                     f'<p>原图坐标 {list(case["bbox_xyxy_px"])}{overlap} · '
                     f'<a href="{case["images"]["original"]}">下载未改动的整图副本</a></p></article>')
    return "\n".join(parts) + "\n</html>\n"


def main():
    names = (HERE / "review_sample.txt").read_text(encoding="utf-8").splitlines()
    with (HERE / "image_cards_source.tsv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert all(names[int(row["sheet"])-1] == row["filename"] for row in rows)
    assert len({row["id"] for row in rows}) == len(rows)
    val_names = {timestamp_key(path.name) for path in VAL.glob("*.jpg")}
    records = [export_case(row, val_names) for row in rows]
    with (HERE / "image_cards.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    (HERE / "index.html").write_text(render_gallery(records), encoding="utf-8")
    print(Counter(record["grade"] for record in records))


if __name__ == "__main__":
    main()
