"""为两批裁图生成逐图可追溯的观察说明，保留已有复核状态。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


LIBRARY = Path(__file__).resolve().parents[1]
PROJECT = LIBRARY.parent / "code2"
STRUCTURE = np.ones((3, 3), dtype=bool)


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def label_components(mask):
    labels, _ = ndimage.label(mask, structure=STRUCTURE)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return [labels == index for index in np.argsort(counts)[::-1][:3] if counts[index] > 0]


def shape_stats(mask):
    y, x = np.nonzero(mask)
    points = np.column_stack((x, y)).astype(np.float64)
    center = points.mean(axis=0)
    xy = points - center
    eig, directions = np.linalg.eigh((xy.T @ xy) / len(xy))
    axis = directions[:, 1]
    if axis[0] < 0:
        axis = -axis
    normal = np.array([-axis[1], axis[0]])
    major = xy @ axis
    minor = xy @ normal
    lo, hi = np.percentile(major, [4, 96])
    span = hi - lo
    elongation = float(np.sqrt((eig[1] + 0.2) / (eig[0] + 0.2)))
    return {
        "center": center, "axis": axis, "normal": normal, "count": len(points),
        "span": span, "elongation": elongation, "major": major, "minor": minor, "lo": lo, "hi": hi,
    }


def axis_name(axis):
    angle = float(abs(np.degrees(np.arctan2(axis[1], axis[0]))))
    if angle <= 24:
        return "近水平方向"
    if angle >= 66:
        return "近竖直方向"
    return "左上至右下方向" if axis[1] >= 0 else "左下至右上方向"


def offset_name(vector):
    vx, vy = vector
    if abs(vx) > 1.8 * abs(vy):
        return "右侧" if vx > 0 else "左侧"
    if abs(vy) > 1.8 * abs(vx):
        return "下侧" if vy > 0 else "上侧"
    return ("右" if vx > 0 else "左") + ("下侧" if vy > 0 else "上侧")


def center_offset(component):
    ends = np.linspace(component["lo"], component["hi"], 8)
    major, minor = component["major"], component["minor"]
    medians = []
    for left, right in zip(ends, ends[1:]):
        inside = (major >= left) & (major < right)
        if inside.sum() < max(5, round(component["count"] * 0.04)):
            return None
        medians.append(np.median(minor[inside]))
    chord = np.linspace(medians[0], medians[-1], len(medians))
    offsets = np.asarray(medians) - chord
    center = offsets[2:5]
    offset = float(np.median(center))
    if abs(offset) < max(2.8, component["span"] * 0.075) or np.any(center * offset <= 0):
        return None
    if np.any(offsets[1:-1] * offset < -0.15 * offset**2):
        return None
    return component["normal"] * offset


def parallel_pair(components, minimum_span):
    if len(components) < 2:
        return None
    a, b = components[:2]
    if (b["count"] < a["count"] * 0.36 or min(a["span"], b["span"]) < minimum_span
            or min(a["elongation"], b["elongation"]) < 2.05
            or abs(a["axis"] @ b["axis"]) < 0.94):
        return None
    displacement = b["center"] - a["center"]
    if (abs(displacement @ a["axis"]) > 0.47 * min(a["span"], b["span"])
            or abs(displacement @ a["normal"]) < max(4.0, 0.16 * min(a["span"], b["span"]))):
        return None
    return a["axis"], (a["center"] + b["center"]) / 2


def stable_axes(axes):
    return all(abs(axes[0] @ axis) >= 0.94 and axis_name(axes[0]) == axis_name(axis) for axis in axes[1:])


def observe_shape(smooth, valid):
    height, width = smooth.shape
    dimension = min(height, width)
    minimum_area = max(12, int(valid.sum() * 0.027))
    levels = np.percentile(smooth[valid], [64, 73, 81])
    slices = []
    for level in levels:
        bright = valid & (smooth >= level)
        components = [shape_stats(m) for m in label_components(bright) if m.sum() >= minimum_area]
        slices.append(components)
    pairs = [parallel_pair(components, max(13, dimension * 0.33)) for components in slices]
    if all(pair is not None for pair in pairs):
        axes, midpoints = zip(*pairs)
        if stable_axes(axes) and max(np.linalg.norm(pos - midpoints[0]) for pos in midpoints) < dimension * 0.11:
            return "parallel", f"有两处相隔的窄长亮区，均大致沿{axis_name(axes[0])}延伸。"
    if any(not components for components in slices):
        return None, None
    main = [components[0] for components in slices]
    axes = [component["axis"] for component in main]
    if any(component["span"] < max(13, dimension * 0.45) for component in main):
        return None, None
    if not stable_axes(axes):
        return None, None
    if max(np.linalg.norm(component["center"] - main[0]["center"]) for component in main) > dimension * 0.14:
        return None, None
    if any(len(components) > 1 and components[1]["count"] > components[0]["count"] * 0.50
           for components in slices):
        return None, None
    orientation = axis_name(axes[0])
    if all(component["elongation"] >= 1.60 for component in main):
        offsets = [center_offset(component) for component in main]
        if all(offset is not None for offset in offsets):
            side = offset_name(offsets[0])
            if all(offset_name(offset) == side for offset in offsets[1:]):
                return "bent", f"主要亮区沿{orientation}展开，中段相对两端向{side}弯偏。"
    if all(component["elongation"] >= 2.05 for component in main):
        return "elongated", f"主要亮区呈带状，整体沿{orientation}延伸。"
    return None, None


def bright_position(smooth, valid):
    height, width = smooth.shape
    threshold = np.percentile(smooth[valid], 84)
    y, x = np.nonzero(valid & (smooth >= threshold))
    if len(x) > 0.5 * valid.sum():
        return None
    fx, fy = float(np.median(x) / width), float(np.median(y) / height)
    horizontal = "左" if fx <= 0.35 else "右" if fx >= 0.65 else ""
    vertical = "上" if fy <= 0.35 else "下" if fy >= 0.65 else ""
    if horizontal or vertical:
        return horizontal + vertical + "侧"
    center = (x >= width * 0.20) & (x <= width * 0.80) & (y >= height * 0.20) & (y <= height * 0.80)
    return "中央附近" if center.mean() >= 0.65 else None


def sparse_line(smooth, valid):
    levels = np.percentile(smooth[valid], [90, 93, 96])
    main = []
    for level in levels:
        components = label_components(valid & (smooth >= level))
        if not components or components[0].sum() < 12:
            return None
        part = shape_stats(components[0])
        if part["elongation"] < 3.5 or part["span"] < max(12, min(smooth.shape) * 0.55):
            return None
        main.append(part)
    axes = [part["axis"] for part in main]
    if not stable_axes(axes):
        return None
    if any(np.linalg.norm(part["center"] - main[0]["center"]) > 0.15 * min(smooth.shape) for part in main):
        return None
    return f"多数像素亮度接近，仍可见一条沿{axis_name(axes[0])}延伸的细亮线。"


def measure(gray):
    valid = gray > 4
    footprint = float(valid.mean())
    if not valid.any():
        return "裁图内几乎全是低灰度像素，局部亮带无法辨认。", "dark", {"usable_fraction": 0.0}
    values = gray[valid]
    p10, p50, p90, p98 = [float(x) for x in np.percentile(values, [10, 50, 90, 98])]
    saturated = float(np.mean(values >= 250))
    stats = {"usable_fraction": round(footprint, 4), "gray_percentiles": [p10, p50, p90, p98],
             "saturated_fraction": round(saturated, 4)}
    pixels = gray.astype(np.float32)
    weight = ndimage.gaussian_filter(valid.astype(np.float32), sigma=1.15)
    filtered = ndimage.gaussian_filter(pixels * valid, sigma=1.15)
    smooth = np.divide(filtered, weight, out=np.zeros_like(filtered), where=weight >= 0.35)
    position = bright_position(smooth, valid)
    metric = "pixel_distribution"
    geometry = None
    if footprint >= 0.55 and p90 - p10 >= 12 and p98 >= 28 and saturated < 0.38:
        metric, geometry = observe_shape(smooth, valid)
    if geometry is None and footprint >= 0.55 and p90 - p10 <= 13 and p98 - p50 >= 15 and saturated < 0.03:
        geometry = sparse_line(smooth, valid)
        if geometry:
            metric = "sparse_line"
    sentences = []
    if geometry:
        sentences.append(geometry)
    elif p98 <= 23:
        sentences.append("裁图整体偏暗，可见亮结构很弱。")
        metric = "dark"
    elif p90 - p10 <= 13:
        sentences.append("框内常见灰度值较接近，亮暗差较小。")
        if p98 - p50 >= 15:
            sentences.append("少量像素形成比周边更亮的局部细节。")
        metric = "low_contrast"
    else:
        contrast = "明显" if p90 - p10 >= 45 else "一定"
        if position:
            at = position if position == "中央附近" else f"框内{position}"
            sentences.append(f"较亮部分主要位于{at}，与周围区域有{contrast}的灰度差。")
        else:
            sentences.append(f"裁图内可见{contrast}的亮暗差，亮区分布没有明显集中在一个方位。")
        metric = "pixel_distribution"
    if saturated >= 0.25:
        sentences.append(f"可用画面约有{round(saturated * 100)}%的像素接近白亮，亮区内部细节有限。")
    elif footprint < 0.88:
        sentences.append("裁图包含一部分近黑像素区。")
    return "".join(sentences), metric, stats


def historical_sources(frames, inputs):
    visuals = {r["case_id"]: r for r in read_rows(LIBRARY / "visual_references.jsonl")}
    ncards = PROJECT / "aurora_qwen/runs/grouped_validation_10x4_01/data/image_cards.jsonl"
    cards = {(r["source_sha256"], tuple(r["tight_xyxy_px"])): r for r in read_rows(ncards)}
    history = {}
    for r in inputs:
        case = r["case_id"]
        key = (frames[r["frame_id"]]["sha256"], tuple(r["box"]))
        if case in visuals:
            old = visuals[case]
            if tuple(old["box"]) != key[1] or old["crop"] != r["crop"]:
                raise ValueError(f"历史目视说明未匹配同一裁框：{case}")
            history[case] = (old["observation_zh"].strip(), "original_visual_review", old["crop_sha256"])
        elif key in cards:
            card = cards[key]
            history[case] = (card["evidence"].strip(), f"project_visual_card:{card['id']}", None)
    return history


def load_inputs():
    base = read_rows(LIBRARY / "regions.jsonl")
    negative = read_rows(LIBRARY / "negative_candidates/regions.jsonl")
    frames = read_rows(LIBRARY / "negative_candidates/reviews.jsonl")
    inputs = [{**r, "source_pool": "manual_vortex_roi"} for r in base]
    for row in negative:
        inputs.append({**row, "image": row["image"].removeprefix("../"),
                       "annotation": row["annotation"].removeprefix("../"),
                       "crop": f"negative_candidates/{row['crop']}", "source_pool": "nonvortex_frame_crop"})
    return frames, inputs


def build(output):
    frames, inputs = load_inputs()
    frame_by_id = {row["frame_id"]: row for row in frames}
    historic = historical_sources(frame_by_id, inputs)
    reviewed_path = Path(__file__).with_name("visual_overrides.jsonl")
    reviewed = {row["case_id"]: row for row in read_rows(reviewed_path)} if reviewed_path.is_file() else {}
    def annotate(row):
        content = (LIBRARY / row["crop"]).read_bytes()
        digest = sha256(content).hexdigest()
        if row.get("crop_sha256", digest) != digest:
            raise ValueError(f"裁图哈希不符：{row['case_id']}")
        with Image.open(BytesIO(content)) as image:
            description, metric, stats = measure(np.asarray(image.convert("L")))
        looked = reviewed.get(row["case_id"])
        old = historic.get(row["case_id"])
        if old and old[2] and old[2] != digest:
            raise ValueError(f"历史目视说明的图像哈希不符：{row['case_id']}")
        if looked:
            if looked["crop_sha256"] != digest:
                raise ValueError(f"本次目视说明的图像哈希不符：{row['case_id']}")
            description, source = looked["caption_zh"], "current_visual_review"
        elif old:
            description, source, _ = old
        else:
            source = "pixel_measurement"
        return {
            **row, "crop_sha256": digest, "caption_zh": description, "caption_source": source,
            "pixel_measurement_kind": metric, "pixel_measurements": stats,
            "image": f"../{row['image']}", "crop": f"../{row['crop']}", "annotation": f"../{row['annotation']}",
        }
    with ThreadPoolExecutor(max_workers=8) as pool:
        captions = list(pool.map(annotate, inputs))
    by_id = {row["case_id"]: row for row in captions}
    if len(by_id) != len(inputs):
        raise ValueError("图号重复。")
    updated = []
    for frame in frames:
        record = {"regions": [], "candidate_reviews": []}
        for key in record:
            for roi in frame[key]:
                caption = by_id[roi["case_id"]]
                if roi["box"] != caption["box"] or frame["frame_id"] != caption["frame_id"]:
                    raise ValueError(f"复核框与说明未匹配：{roi['case_id']}")
                record[key].append({
                    **roi, "crop": caption["crop"], "caption_zh": caption["caption_zh"],
                    "caption_source": caption["caption_source"],
                    "caption_reviewed_in_this_run": caption["caption_source"] == "current_visual_review",
                    "evidence": roi.get("evidence") or caption["caption_zh"],
                })
        updated.append({**frame, **record})
    write_rows(output / "regions.jsonl", captions)
    write_rows(output / "reviews.jsonl", updated)
    summary = {
        "frames": len(updated), "regions": len(captions),
        "by_source_pool": dict(Counter(row["source_pool"] for row in captions)),
        "by_caption_source": dict(Counter(row["caption_source"].split(":")[0] for row in captions)),
        "by_region_status": dict(Counter(roi["status"] for frame in updated
                                        for key in ("regions", "candidate_reviews") for roi in frame[key])),
        "by_measurement_kind": dict(Counter(row["pixel_measurement_kind"] or "pixel_distribution"
                                           for row in captions)),
        "prior_positive_evidence_audit": {
            "with_existing_text": sum(bool(r["pre_review_hint"]["evidence_zh"].strip())
                                      for r in inputs if r["source_pool"] == "manual_vortex_roi"),
            "historical_visual_references": len(read_rows(LIBRARY / "visual_references.jsonl")),
            "prior_winding_marked_confirmed": sum(r["winding_confirmed"]
                                                  for r in read_rows(LIBRARY / "visual_references.jsonl")),
        },
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != LIBRARY:
        raise ValueError("输出目录须为程序版知识库的子目录。")
    output.mkdir(exist_ok=True)
    build(output)


if __name__ == "__main__":
    main()
