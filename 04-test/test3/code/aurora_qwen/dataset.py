"""标注与训练数据。流程：旧框 → 人工判读 → 事件分组 → 任务样本。"""

from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import random
import re

from .geometry import area, intersection, pixel_box, tiles_for
from .paired_splits import ALL_VERSIONS_MODE, PAIRED_MODES, paired_roi_pairs, validate_paired_splits
from .prompts import VERDICTS, valid_phrase
from .storage import digest, json_dump, json_read, jsonl_dump, jsonl_read, observation_date, open_rgb

PENDING = "pending"
POSITIVE = "supports_vortex"
SPLITS = ("train", "val", "test")


def bootstrap_reviews(annotations: Path, hints: Path | None, out: Path):
    """历史框用于定位标注入口，历史描述作为提示保留，默认全部待人工审核。"""
    pre_review = {(row["image_id"], tuple(row["bbox_xyxy_px"])): row
                  for row in jsonl_read(hints)} if hints else {}
    records = []
    for path in sorted(annotations.glob("*/annotation.json")):
        annotation = json_read(path)
        rows = []
        for region in annotation["regions"]:
            box = region["bbox_xyxy_px"]
            hint = pre_review.get((annotation["image_id"], tuple(box)), {})
            rows.append({"box": box, "status": PENDING, "evidence": "", "phrase": "", "morphology": "",
                         "pre_review_hint": {key: hint[key] for key in (
                             "review_status", "observation_zh", "limitation_zh") if key in hint}})
        records.append({
            "frame_id": annotation["image_id"],
            "image": str((path.parent / annotation["original_path"]).resolve()),
            "date": observation_date(annotation["source_filename"]),
            "event_id": None, "sha256": annotation["source_sha256"],
            "size_wh": [annotation["width"], annotation["height"]],
            "complete": False, "regions": rows, "candidate_reviews": [],
        })
    if not records:
        raise ValueError(f"未找到标注：{annotations}")
    if out.exists():
        raise FileExistsError(out)
    jsonl_dump(out, records)
    print(f"导出 {len(records)} 帧待复核标注 → {out}")


def queue_candidates(source: Path, runs: Path, out: Path, top: int):
    """把实际模型候选生成待审项，保留人工框、已有复核和固定的划分。"""
    if top < 1:
        raise ValueError("--top-k 必须为正。")
    if out.exists():
        raise FileExistsError(out)
    rows = list(jsonl_read(source))
    _unique_frames(rows)
    appended = 0
    for row in rows:
        frame_id = row["frame_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", frame_id):
            raise ValueError(f"无效帧编号: {frame_id}")
        candidate_file = runs / frame_id / "03_candidates.json"
        if not candidate_file.is_file():
            continue
        image = (source.parent / row["image"]).resolve()
        source_sha = row.get("sha256") or digest(image)
        run = json_read(candidate_file.parent / "00_manifest.json")
        if run["backend"] != "local" or run["image_sha256"] != source_sha:
            raise ValueError(f"{frame_id} 的候选来源或原图哈希不符。")
        existing = row.setdefault("candidate_reviews", [])
        seen = {tuple(region["box"]) for region in (*row.get("regions", []), *existing)}
        for candidate in json_read(candidate_file)["merged"][:top]:
            box = tuple(candidate["box"])
            if box in seen:
                continue
            if pixel_box(box, tuple(run["size_wh"])) != box:
                raise ValueError(f"{frame_id} 的候选坐标无效。")
            existing.append({"box": list(box), "status": PENDING, "evidence": "",
                             "origin": {"file": str(candidate_file.resolve()), "candidate_id": candidate["id"],
                                        "sources": candidate["sources"]}})
            seen.add(box)
            appended += 1
    if not appended:
        raise ValueError("未找到可新增的候选。请检查批量运行目录和原始清单是否对应。")
    for row in rows:
        row["image"] = str((source.parent / row["image"]).resolve())
    jsonl_dump(out, rows)
    print(f"追加 {appended} 个候选待复核 → {out}")


def _normalize_row(row, base: Path, events: dict[str, str], night_proxy: bool):
    """复用同一校验入口，确保训练、评估与训练索引读取相同坐标制。"""
    frame_id = row["frame_id"]
    if not isinstance(frame_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", frame_id):
        raise ValueError(f"无效帧编号: {frame_id}")
    path = (base / row["image"]).resolve()
    date = row.get("date") or observation_date(path.name)
    match = isinstance(date, str) and re.fullmatch(r"\d{8}", date)
    if not match:
        raise ValueError(f"{frame_id} 缺少 YYYYMMDD 日期。")
    declared, mapped = row.get("event_id"), events.get(date)
    if declared and mapped and declared != mapped:
        raise ValueError(f"{frame_id} 的 event_id 与事件表冲突。")
    event = declared or mapped or (f"night:{date}" if night_proxy else None)
    if not isinstance(event, str) or not event.strip():
        raise ValueError(f"{frame_id} 缺少事件分组。开发阶段可用 --night-proxy。")
    size = open_rgb(path).size
    if row.get("size_wh") and tuple(row["size_wh"]) != size:
        raise ValueError(f"{frame_id} 原图尺寸发生变化。")
    sha = digest(path)
    if row.get("sha256") and sha != row["sha256"]:
        raise ValueError(f"{frame_id} 原图哈希发生变化。")
    if not isinstance(row.get("complete", False), bool):
        raise ValueError(f"{frame_id} 的 complete 必须为布尔值。")
    cleaned = {**row, "image": str(path), "event_id": event, "date": date, "sha256": sha,
               "size_wh": list(size), "complete": row.get("complete", False)}
    for field in ("regions", "candidate_reviews"):
        clean_entries = []
        for entry in row.get(field, []):
            box = entry["box"]
            if (not isinstance(box, list) or any(type(value) is not int for value in box)
                    or pixel_box(box, size) != tuple(box)):
                raise ValueError(f"{frame_id} 有坐标无效的 {field} 框: {box}")
            if entry["status"] not in (*VERDICTS, PENDING):
                raise ValueError(f"{frame_id} 包含未支持的复核状态。")
            if field == "regions" and cleaned["complete"] and entry["status"] == PENDING:
                raise ValueError(f"{frame_id} 标为 complete，但有待审区域。")
            clean_entries.append(entry)
        cleaned[field] = clean_entries
    return cleaned


def _group_tokens(row):
    return ("event", row["event_id"]), ("date", row["date"]), ("sha256", row["sha256"])


def _unique_frames(records):
    if len({row["frame_id"] for row in records}) != len(records):
        raise ValueError("帧编号重名，无法对齐推理结果。")


def split_dataset(source: Path, out: Path, events: dict[str, str], night_proxy: bool, seed: int,
                  *, held_out_fraction: float = 0.15):
    if not 0 < held_out_fraction < 0.5:
        raise ValueError("验证和测试各自的分组比例必须大于 0 且小于 0.5。")
    records = [_normalize_row(row, source.parent, events, night_proxy) for row in jsonl_read(source)]
    if not records:
        raise ValueError("复核清单为空。")
    _unique_frames(records)
    # 并查集同时合并共享日期、事件及二进制原图的记录。
    parents = list(range(len(records)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    owners = {}
    for index, row in enumerate(records):
        for key in _group_tokens(row):
            other = owners.setdefault(key, index)
            parents[root(index)] = root(other)
    grouped = defaultdict(list)
    for index, row in enumerate(records):
        grouped[root(index)].append(row)
    components = sorted(grouped.values(), key=lambda rows: min(row["frame_id"] for row in rows))
    random.Random(seed).shuffle(components)
    # 独立组少于三个时全部留给开发，以免把一组内部图像拆开。
    count = len(components)
    held_out = min(max(1, round(count * held_out_fraction)), (count - 1) // 2) if count >= 3 else 0
    for index, group in enumerate(components):
        partition = "test" if index < held_out else "val" if index < 2 * held_out else "train"
        names = sorted(row["frame_id"] for row in group)
        group_id = hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]
        for row in group:
            row.update(split=partition, group_id=group_id,
                       event_basis="night_proxy" if row["event_id"].startswith("night:") else "event")
    if out.exists():
        raise FileExistsError(out)
    jsonl_dump(out, records)
    print(f"分组 {count} 组，帧数 {dict(Counter(row['split'] for row in records))} → {out}")


def load_splits(path: Path) -> list[dict]:
    records = [_normalize_row(row, path.parent, {}, False) for row in jsonl_read(path)]
    _unique_frames(records)
    if any(row.get("split_mode") in PAIRED_MODES for row in records):
        validate_paired_splits(records)
        return records
    seen = {}
    for row in records:
        if row.get("split") not in SPLITS or not row.get("group_id"):
            raise ValueError("请先用 split-data 生成有效清单。")
        for key in (*_group_tokens(row), ("group", row["group_id"])):
            if seen.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"发现跨划分数据重合: {key}")
    return records


def _box_view(row, region):
    return {"image": row["image"], "box": region["box"]}


def _triplets(records):
    """使用不同事件/日期分组的人工确认结构，忽略未审框和不充分证据。"""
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
        # 优先选人工使用同一外观分型标注的近邻反例。
        hard = [(other, region) for other, region in contrasts
                if region.get("morphology") == query["morphology"]] or contrasts
        p_row, positive = related[index % len(related)]
        n_row, negative = hard[index % len(hard)]
        yield from _comparison_rows(row, query, p_row, positive, n_row, negative)


def _comparison_rows(row, query, p_row, positive, n_row, negative):
    common = {"query": _box_view(row, query), "query_group": row["group_id"],
              "positive_group": p_row["group_id"], "negative_group": n_row["group_id"],
              "partition": row["split"]}
    yield {**common, "kind": "image_image", "positive": _box_view(p_row, positive),
           "negative": _box_view(n_row, negative)}
    if positive.get("evidence", "").strip() and negative.get("evidence", "").strip():
        yield {**common, "kind": "image_text", "positive": {"text": positive["evidence"]},
               "negative": {"text": negative["evidence"]}}


def _sft_rows(records, cfg):
    for row in records:
        size = tuple(row["size_wh"])
        tiles = tiles_for(size, cfg.inference["scales"], cfg.inference["overlap"])
        shared = {"image": row["image"], "frame_id": row["frame_id"], "partition": row["split"],
                  "group_id": row["group_id"], "date": row["date"], "event_id": row["event_id"],
                  "sha256": row["sha256"]}
        located = set()
        for tile in tiles:
            positives = [region for region in row["regions"] if region["status"] == POSITIVE
                         and intersection(tile.box, region["box"]) == area(region["box"])]
            # 同一尺度中的同一组真框只留一个窗口，控制图块变体的重复权重。
            pair = (tile.scale, tuple(tuple(region["box"]) for region in positives))
            if pair in located:
                continue
            visible = [region for region in row["regions"] if intersection(tile.box, region["box"])]
            ambiguous = any(region["status"] in {PENDING, "insufficient"}
                            or (region["status"] == POSITIVE and region not in positives)
                            for region in visible)
            phrase = next((valid_phrase(region.get("phrase")) for region in positives
                           if valid_phrase(region.get("phrase"))), "")
            # 坐标和短语可分别监督。负窗口必须来自完整复核帧。
            if not ambiguous and (positives or row["complete"]):
                located.add(pair)
                answer = {"boxes": [tile.to_qwen(tuple(region["box"])) for region in positives]}
                if phrase or not positives:
                    answer["detector_phrase"] = phrase
                yield {**shared, "task": "localize", "box": tile.box,
                       "answer": answer, "reference_ids": row.get("reference_ids", [])}
        for region in (*row["regions"], *row["candidate_reviews"]):
            if region["status"] == PENDING or not region.get("evidence", "").strip():
                continue
            yield {**shared, "task": "verify", "box": region["box"],
                   "answer": {"verdict": region["status"], "evidence": region["evidence"],
                              "card_ids": region.get("card_ids", [])},
                   "reference_ids": region.get("reference_ids", row.get("reference_ids", []))}


def prepare_training(manifest: Path, out: Path, cfg, *, include_test_embedding: bool = False):
    rows = load_splits(manifest)
    mode = rows[0].get("split_mode") if rows else None
    paired = mode in PAIRED_MODES
    partitions = ("train",) if mode == ALL_VERSIONS_MODE else ("train", "val")
    if include_test_embedding:
        partitions += ("test",)
    out.mkdir(parents=True, exist_ok=False)
    counts, coverage = {}, []
    for partition in partitions:
        subset = [row for row in rows if row["split"] == partition]
        if paired:
            triplets = [row for pair in paired_roi_pairs(subset) for row in _comparison_rows(*pair)]
        else:
            triplets = list(_triplets(subset))
        jsonl_dump(out / f"{partition}_embedding.jsonl", triplets)
        counts[partition] = {"triplets": len(triplets)}
        sft = []
        if partition != "test":
            sft = list(_sft_rows(subset, cfg))
            jsonl_dump(out / f"{partition}_instruct.jsonl", sft)
            counts[partition]["instruct"] = dict(Counter(row["task"] for row in sft))
        if paired:
            use = Counter(row[key]["image"] for row in triplets if row["kind"] == "image_image"
                          for key in ("query", "positive", "negative"))
            sft_use = Counter(row["frame_id"] for row in sft)
            if (set(use) != {row["image"] for row in subset}
                    or (partition != "test" and set(sft_use) != {row["frame_id"] for row in subset})):
                raise ValueError(f"配对模式 {partition} 的监督记录未覆盖所有图像。")
            captures = len({row["capture_id"] for row in subset})
            counts[partition].update(embedding_captures=captures, embedding_frames=len(use))
            if partition != "test":
                counts[partition].update(instruct_captures=captures, instruct_frames=len(sft_use))
            coverage.extend({"capture_id": row["capture_id"], "frame_id": row["frame_id"],
                             "split": partition, "variant": row["variant"],
                             "embedding_image_uses": use[row["image"]],
                             "instruct_records": sft_use[row["frame_id"]]} for row in subset)
    policy = {
        "allowed_train_dates": sorted({row["date"] for row in rows if row["split"] == "train"}),
        "event_by_date": {row["date"]: row["event_id"] for row in rows},
        "split_manifest": str(manifest.resolve()), "split_manifest_sha256": digest(manifest),
        "counts": counts,
    }
    if paired:
        policy["split_mode"] = mode
        jsonl_dump(out / "capture_coverage.jsonl", coverage)
    json_dump(out / "data_policy.json", policy)
    print(f"可用训练记录 {counts} → {out}")
