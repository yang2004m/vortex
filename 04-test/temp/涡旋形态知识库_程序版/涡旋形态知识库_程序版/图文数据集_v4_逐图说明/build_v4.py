"""用逐图目视说明重建 v4 数据集：说明替换，划分、标签、配对身份保持不变。"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DIR = Path(__file__).resolve().parent
KB = DIR.parent
V3 = KB / "图文数据集_v3_形状判读"
CAPTIONS = DIR / "captions" / "captions.jsonl"
POSITIVE = "supports_vortex"


def rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_rows(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def box_view(row, region):
    return {"image": row["image"], "box": region["box"]}


def triplets(records):
    """与 code2 aurora_qwen.dataset._triplets 一致的配对逻辑。"""
    positives, negatives = [], []
    for row in records:
        for region in row["regions"]:
            if region["status"] == POSITIVE and region.get("morphology"):
                positives.append((row, region))
        for region in (*row["regions"], *row["candidate_reviews"]):
            if region["status"] == "other_shape":
                negatives.append((row, region))
    for index, (row, query) in enumerate(positives):
        group = row["group_id"]
        related = [(other, region) for other, region in positives if other["group_id"] != group
                   and region["morphology"] == query["morphology"]]
        contrasts = [(other, region) for other, region in negatives if other["group_id"] != group]
        if not related or not contrasts:
            continue
        hard = [(other, region) for other, region in contrasts
                if region.get("morphology") == query["morphology"]] or contrasts
        p_row, positive = related[index % len(related)]
        n_row, negative = hard[index % len(hard)]
        common = {"query": box_view(row, query), "query_group": group,
                  "positive_group": p_row["group_id"], "negative_group": n_row["group_id"],
                  "partition": row["split"]}
        yield {**common, "kind": "image_image", "positive": box_view(p_row, positive),
               "negative": box_view(n_row, negative)}
        if positive.get("evidence", "").strip() and negative.get("evidence", "").strip():
            yield {**common, "kind": "image_text", "positive": {"text": positive["evidence"]},
                   "negative": {"text": negative["evidence"]}}


def apply_captions(frames, index):
    for frame in frames:
        replaced = {}
        for field in ("regions", "candidate_reviews"):
            replaced[field] = []
            for item in frame[field]:
                entry = index[item["case_id"]]
                replaced[field].append({
                    **item,
                    "caption_zh": entry["caption_zh"],
                    "evidence": entry["caption_zh"],
                    "caption_source": "vision_v4",
                    "shape_observation": entry["shape_observation"],
                    "caption_reviewed_in_this_run": True,
                })
        yield {**frame, **replaced}


def gallery_html(index):
    cards = [{
        "id": row["case_id"],
        "kind": "vortex" if row["source_pool"] == "manual_vortex_roi" else "nonvortex",
        "filename": row["filename"],
        "crop": row["crop"],
        "image": row["image"],
        "caption": row["caption_zh"],
        "source": "逐图目视",
    } for row in sorted(index, key=lambda r: (r["source_pool"] != "manual_vortex_roi", r["case_id"]))]
    payload = json.dumps(cards, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (V3 / "查看逐图说明.html").read_text("utf-8")
    template, changes = re.subn(r'(<script id="dataset" type="application/json">).*?(</script>)',
                                lambda m: m[1] + payload + m[2], template, count=1, flags=re.S)
    if changes != 1:
        raise ValueError("无法定位图鉴中的数据。")
    options = ('<select id="source">\n'
               '        <option value="">全部说明来源</option>\n'
               '        <option>逐图目视</option>\n'
               '      </select>')
    template, changes = re.subn(r'<select id="source">.*?</select>', options, template, count=1, flags=re.S)
    if changes != 1:
        raise ValueError("无法定位图鉴来源筛选。")
    template = template.replace("极光截图和形状说明", "极光截图和逐图说明")
    return template


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captions", type=Path, default=CAPTIONS)
    parser.add_argument("--out", type=Path, default=DIR)
    options = parser.parse_args()
    out = options.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    caption_rows = rows(options.captions)
    index = {row["case_id"]: row for row in caption_rows}
    if len(index) != len(caption_rows):
        raise ValueError("说明里有重复 case_id。")

    source = rows(V3 / "regions.jsonl")
    missing = {row["case_id"] for row in source} - set(index)
    extra = set(index) - {row["case_id"] for row in source}
    if missing or extra:
        raise ValueError(f"说明覆盖不符：缺 {len(missing)} 条，多 {len(extra)} 条。")

    rebuilt = []
    for row in source:
        entry = index[row["case_id"]]
        rebuilt.append({
            **row,
            "caption_zh": entry["caption_zh"],
            "caption_source": "vision_v4",
            "caption_origin_v3": row["caption_source"],
            "shape_observation": row["shape_observation"],
        })
    write_rows(out / "regions.jsonl", rebuilt)

    lookup = {row["case_id"]: row for row in rebuilt}
    splits = list(apply_captions(rows(V3 / "split.jsonl"), lookup))
    write_rows(out / "split.jsonl", splits)
    write_rows(out / "reviews.jsonl", apply_captions(rows(V3 / "reviews.jsonl"), lookup))

    divided = defaultdict(list)
    for frame in splits:
        divided[frame["split"]].append(frame)
    destinations = out / "embedding"
    destinations.mkdir(exist_ok=True)
    counts = {}
    for name in ("train", "val", "test"):
        updated = list(triplets(divided[name]))
        previous = rows(V3 / "embedding" / f"{name}_embedding.jsonl")
        if len(updated) != len(previous):
            raise ValueError(f"{name} 的配对数量变化。")
        for old, new in zip(previous, updated):
            if old["kind"] == "image_text":
                old = {k: v for k, v in old.items() if k not in ("positive", "negative")}
                new = {k: v for k, v in new.items() if k not in ("positive", "negative")}
            if old != new:
                raise ValueError(f"{name} 的配对身份或分组变化。")
        write_rows(destinations / f"{name}_embedding.jsonl", updated)
        counts[name] = len(updated)

    (out / "查看逐图说明.html").write_text(gallery_html(rebuilt), encoding="utf-8", newline="\n")

    lengths = [len(row["caption_zh"]) for row in caption_rows]
    summary = {
        "regions": len(rebuilt),
        "status": dict(Counter(row["status"] for row in rebuilt)),
        "caption_sources": dict(Counter(row["caption_source"] for row in rebuilt)),
        "caption_origin_v3": dict(Counter(row["caption_origin_v3"] for row in rebuilt)),
        "shape_observations": dict(Counter(row["shape_observation"] for row in rebuilt)),
        "caption_length": {
            "min": min(lengths), "max": max(lengths),
            "mean": round(sum(lengths) / len(lengths), 1),
            "under_40": sum(1 for n in lengths if n < 40),
            "over_110": sum(1 for n in lengths if n > 110),
        },
        "distinct_captions": len({row["caption_zh"] for row in caption_rows}),
        "embedding_rows": counts,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
