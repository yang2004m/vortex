"""从原标记为非涡旋的每个图像文件抽取一张候选裁图。"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageFilter


LIBRARY = Path(__file__).resolve().parents[1]
DEFAULT_SEED = 20261126


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def integral(image):
    return np.pad(image.cumsum(0, dtype=np.float64).cumsum(1), ((1, 0), (1, 0)))


def rectangle_mean(table, x, y, w, h):
    return (table[y + h, x + w] - table[y + h, x] - table[y, x + w] + table[y, x]) / (w * h)


def blurred(image, valid, coverage, radius):
    signal = np.asarray(Image.fromarray(image * valid).filter(ImageFilter.BoxBlur(radius)),
                        dtype=np.float32)
    weight = np.asarray(coverage.filter(ImageFilter.BoxBlur(radius)), dtype=np.float32) / 255
    return np.divide(signal, weight, out=np.zeros_like(signal), where=weight >= 0.25)


def ranked_windows(gray, size, rng):
    height, width = gray.shape
    valid = gray >= 5
    coverage = Image.fromarray(valid.astype(np.uint8) * 255)
    near = blurred(gray, valid, coverage, 2)
    far = blurred(gray, valid, coverage, 11)
    bright_structure = integral(np.maximum(near - far, 0) * valid)
    foreground = integral(valid)
    w, h = size
    for scale in (1, 0.75, 0.5):
        cw = min(width, max(24, round(w * scale)))
        ch = min(height, max(24, round(h * scale)))
        x_start, y_start = rng.integers(0, 5, size=2)
        gx = np.unique(np.r_[0, np.arange(x_start, width - cw + 1, 5), width - cw])
        gy = np.unique(np.r_[0, np.arange(y_start, height - ch + 1, 5), height - ch])
        x, y = [axis.ravel() for axis in np.meshgrid(gx, gy)]
        fraction = rectangle_mean(foreground, x, y, cw, ch)
        ix, iy = cw // 5, ch // 5
        full = rectangle_mean(bright_structure, x, y, cw, ch)
        centre = rectangle_mean(bright_structure, x + ix, y + iy, cw - 2 * ix, ch - 2 * iy)
        score = 0.5 * (full + centre)
        eligible = np.flatnonzero(fraction >= 0.98)
        if len(eligible):
            best = eligible[np.argsort(score[eligible], kind="stable")[-16:]]
            chosen = int(rng.choice(best))
            break
    else:
        chosen = int(np.lexsort((score, fraction))[-1])
    box = [int(x[chosen]), int(y[chosen]), int(x[chosen] + cw), int(y[chosen] + ch)]
    return box, float(score[chosen]), float(fraction[chosen])


def context_box(box, size):
    x0, y0, x1, y1 = box
    w, h = size
    dx, dy = (x1 - x0) * 0.65, (y1 - y0) * 0.65
    return [max(0, math.floor(x0 - dx)), max(0, math.floor(y0 - dy)),
            min(w, math.ceil(x1 + dx)), min(h, math.ceil(y1 + dy))]


def sample_crop(image, frame_id, dimensions, seed):
    seed_bytes = sha256(f"{seed}:{frame_id}".encode("ascii")).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed_bytes, "little"))
    size = dimensions[rng.integers(len(dimensions))].tolist()
    gray = np.asarray(image.convert("L"))
    box, structure, coverage = ranked_windows(gray, size, rng)
    x0, y0, x1, y1 = box
    patch = gray[y0:y1, x0:x1]
    p10, p90 = np.percentile(patch, [10, 90])
    saturation = float(np.mean(patch >= 250))
    flags = []
    if coverage < 0.98:
        flags.append("limited_sky_area")
    if (p90 - p10 < 20 and structure < 3) or p90 < 18:
        flags.append("weak_structure")
    if saturation >= 0.25:
        flags.append("strong_saturation")
    return box, {
        "coverage": round(coverage, 4), "structure_score": round(structure, 3),
        "luminance_p10": round(float(p10), 1), "luminance_p90": round(float(p90), 1),
        "saturated_fraction": round(saturation, 4),
    }, flags


def observation_key(frame):
    match = re.search(r"N[0-9]{8}G[0-9]{6}", frame["source_filename"])
    if not match:
        raise ValueError(f"无法提取观测时刻：{frame['source_filename']}")
    return match[0]


def donor_dimensions(regions):
    sizes = np.asarray([(x1 - x0, y1 - y0) for region in regions
                        for x0, y0, x1, y1 in [region["box"]]])
    lower, upper = np.percentile(sizes, [5, 95], axis=0)
    return sizes[np.all((sizes >= lower) & (sizes <= upper), axis=1)]


def generate(output, seed):
    if output.parent != LIBRARY or output == LIBRARY:
        raise ValueError("输出目录须位于程序版知识库下。")
    frames = read_rows(LIBRARY / "reviews.jsonl")
    dimensions = donor_dimensions(read_rows(LIBRARY / "regions.jsonl"))
    labels_by_observation = defaultdict(set)
    for frame in frames:
        labels_by_observation[observation_key(frame)].add(frame["source_user_is_vortex"])
    crops = output / "crops"
    crops.mkdir(parents=True)
    index, combined = [], []
    for frame in frames:
        image_path = LIBRARY / frame["image"]
        target_frame = {
            **frame, "image": f"../{frame['image']}", "source_annotation": f"../{frame['source_annotation']}",
            "regions": [{**region, "crop": f"../{region['crop']}"} for region in frame["regions"]],
            "candidate_reviews": list(frame["candidate_reviews"]),
        }
        combined.append(target_frame)
        if frame["source_user_is_vortex"] is not False:
            continue
        case = f"NEG{len(index) + 1:05d}"
        obs = observation_key(frame)
        crop = crops / f"{case}.png"
        with Image.open(image_path) as image:
            if tuple(frame["size_wh"]) != image.size:
                raise ValueError(f"图像尺寸不匹配：{frame['frame_id']}")
            box, quality, flags = sample_crop(image, frame["frame_id"], dimensions, seed)
            image.crop(box).save(crop)
        if len(labels_by_observation[obs]) > 1:
            flags.append("mixed_source_labels")
        record = {
            "case_id": case, "frame_id": frame["frame_id"], "filename": frame["source_filename"],
            "date": frame["date"], "observation_key": obs, "image": target_frame["image"],
            "annotation": target_frame["source_annotation"], "source_sha256": frame["sha256"],
            "crop": crop.relative_to(output).as_posix(), "crop_sha256": sha256(crop.read_bytes()).hexdigest(),
            "box": box, "context_box": context_box(box, frame["size_wh"]),
            "source_user_is_vortex": False, "status": "pending",
            "quality": quality, "quality_flags": flags,
        }
        index.append(record)
        target_frame["candidate_reviews"].append({
            "case_id": case, "box": box, "crop": record["crop"], "context_box": record["context_box"],
            "status": "pending", "morphology": "", "evidence": "", "phrase": "",
            "origin": {"method": "structure_weighted_random_crop", "quality_flags": flags},
        })
        if len(index) % 500 == 0:
            print(f"已生成 {len(index)} 张候选裁图", flush=True)
    write_rows(output / "regions.jsonl", index)
    write_rows(output / "reviews.jsonl", combined)
    summary = {
        "seed": seed, "crops": len(index), "observations": len({r["observation_key"] for r in index}),
        "dates": len({r["date"] for r in index}),
        "quality_flags": dict(Counter(flag for row in index for flag in row["quality_flags"])),
        "mixed_label_observations": len({r["observation_key"] for r in index
                                         if "mixed_source_labels" in r["quality_flags"]}),
        "status": "pending",
        "crop_source": "source_user_is_vortex:false",
    }
    with (output / "summary.json").open("x", encoding="utf-8", newline="\n") as target:
        json.dump(summary, target, ensure_ascii=False, indent=2)
        target.write("\n")
    print(json.dumps(summary, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    generate(args.output.resolve(), args.seed)


if __name__ == "__main__":
    main()
