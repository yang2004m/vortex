"""按同一拍摄时刻的不同处理版本构建配对实验。"""

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .storage import json_dump, jsonl_dump, jsonl_read


PAIRED_MODE = "paired_by_version"
PARTITION_VERSIONS = {"train": "c", "val": "h", "test": "r"}
FRAME_NAME = re.compile(
    r"(?:(?P<variant>[a-z0-9]+)_)?(?P<capture>N[0-9]{8}G[0-9]{6})\.[^.]+", re.IGNORECASE
)


def _capture_and_version(row):
    filename = row["source_filename"]
    match = FRAME_NAME.fullmatch(filename)
    if not match:
        raise ValueError(f"文件名无法识别拍摄时间和版本：{filename}")
    capture = match["capture"].upper()
    timestamp = datetime.strptime(capture[1:9] + capture[10:], "%Y%m%d%H%M%S")
    if timestamp.strftime("%Y%m%d") != row["date"]:
        raise ValueError(f"文件名日期与标注不符：{filename}")
    return capture, (match["variant"] or "plain").lower()


def validate_paired_splits(records):
    """允许拍摄时刻跨集合，按真实版本检查配对与图像身份。"""
    capture_sets = {partition: set() for partition in PARTITION_VERSIONS}
    seen_images = set()
    for row in records:
        capture, version = _capture_and_version(row)
        partition = row.get("split")
        if (row.get("split_mode") != PAIRED_MODE or PARTITION_VERSIONS.get(partition) != version
                or row.get("variant") != version or row.get("capture_id") != capture
                or row.get("group_id") != capture):
            raise ValueError(f"配对模式字段或版本与划分不符：{row['frame_id']}")
        if capture in capture_sets[partition]:
            raise ValueError(f"同一集合中的时刻有重复记录：{partition} {capture}")
        if row["sha256"] in seen_images:
            raise ValueError(f"配对数据包含重复原图哈希：{row['frame_id']}")
        capture_sets[partition].add(capture)
        seen_images.add(row["sha256"])
    training = capture_sets["train"]
    if not training or any(captures != training for captures in capture_sets.values()):
        raise ValueError("训练、验证和测试的拍摄时刻必须完全对应。")


def paired_roi_pairs(records):
    """每个确认为正的 ROI 和每个非涡旋反例都参与对比配对。"""
    positives, negatives = [], []
    for row in sorted(records, key=lambda item: item["capture_id"]):
        is_vortex = row.get("source_user_is_vortex")
        if type(is_vortex) is not bool:
            raise ValueError(f"配对帧缺少原人工类别：{row['frame_id']}")
        if is_vortex:
            boxes = [box for box in row["regions"] if box["status"] == "supports_vortex"]
            pool = positives
        else:
            boxes = [box for box in row["candidate_reviews"] if box["status"] == "other_shape"]
            pool = negatives
        if not boxes or not all(box.get("evidence", "").strip() for box in boxes):
            raise ValueError(f"配对帧缺少裁框或逐图说明：{row['frame_id']}")
        pool.extend((row, box) for box in boxes)
    if len({row["capture_id"] for row, _ in positives}) < 2 or not negatives:
        raise ValueError("配对训练需要不同拍摄时刻的正例和非涡旋反例。")

    count = len(positives)
    for index in range(max(count, len(negatives))):
        query_row, query = positives[index % count]
        # 从正例列表的另一半开始，遇到相同拍摄时刻再向后找。
        match = (index + count // 2) % count
        while positives[match][0]["capture_id"] == query_row["capture_id"]:
            match = (match + 1) % count
        positive_row, positive = positives[match]
        negative_row, negative = negatives[index % len(negatives)]
        yield query_row, query, positive_row, positive, negative_row, negative


def _resolve_record_paths(row, base):
    if row.get("source_annotation"):
        annotation = (base / row["source_annotation"]).resolve()
        if not annotation.is_file():
            raise FileNotFoundError(annotation)
        row["source_annotation"] = str(annotation)
    for box in (*row["regions"], *row["candidate_reviews"]):
        if box.get("crop"):
            crop = (base / box["crop"]).resolve()
            if not crop.is_file():
                raise FileNotFoundError(crop)
            box["crop"] = str(crop)


def _paired_image_cards(source, train_hashes):
    chosen = []
    for card in jsonl_read(source):
        if card.get("source_sha256") not in train_hashes:
            continue
        files = {kind: (source.parent / card["files"][kind]).resolve() for kind in ("tight", "context")}
        for path in files.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        chosen.append({**card, "files": {kind: str(path) for kind, path in files.items()}})
    if not chosen:
        raise ValueError("参考图清单中没有匹配训练版本原图哈希的卡片。")
    return chosen


def split_by_version(source: Path, image_cards: Path, out: Path):
    """从已有数据集的逐帧清单导出 c/h/r 配对清单与训练图像卡。"""
    from .dataset import load_splits

    if out.exists():
        raise FileExistsError(out)
    source_rows = load_splits(source)
    captures = defaultdict(dict)
    input_versions = Counter()
    for row in source_rows:
        capture, version = _capture_and_version(row)
        if version in captures[capture]:
            raise ValueError(f"时间戳版本出现重复：{capture} {version}")
        captures[capture][version] = row
        input_versions[version] += 1

    partitions = {partition: [] for partition in PARTITION_VERSIONS}
    pairs, conflicts = [], []
    for capture, versions in sorted(captures.items()):
        pair = {"capture_id": capture}
        for partition, version in PARTITION_VERSIONS.items():
            if version not in versions:
                raise ValueError(f"时刻 {capture} 缺少 {version}_ 版本。")
            row = {**versions[version], "split_mode": PAIRED_MODE, "capture_id": capture,
                   "variant": version, "split": partition, "group_id": capture}
            _resolve_record_paths(row, source.parent)
            partitions[partition].append(row)
            pair[partition] = {key: row[key] for key in ("frame_id", "source_filename", "image",
                                                        "sha256", "variant", "source_user_is_vortex",
                                                        "source_annotation", "complete")}
        pairs.append(pair)
        if pair["train"]["source_user_is_vortex"] != pair["test"]["source_user_is_vortex"]:
            conflicts.append(pair)

    combined = [row for partition in PARTITION_VERSIONS for row in partitions[partition]]
    validate_paired_splits(combined)
    cards = _paired_image_cards(image_cards, {row["sha256"] for row in partitions["train"]})
    summary = {
        "split_mode": PAIRED_MODE,
        "source_manifest": str(source.resolve()),
        "capture_count": len(captures),
        "source_frames": len(source_rows),
        "input_versions": dict(sorted(input_versions.items())),
        "unassigned_versions": {v: n for v, n in sorted(input_versions.items()) if v not in PARTITION_VERSIONS.values()},
        "train_test_label_conflicts": len(conflicts),
        "train_test_label_consistent": len(captures) - len(conflicts),
        "training_image_cards": len(cards),
        "partitions": {
            partition: {"version": PARTITION_VERSIONS[partition], "frames": len(rows),
                        "vortex_frames": sum(row["source_user_is_vortex"] is True for row in rows),
                        "non_vortex_frames": sum(row["source_user_is_vortex"] is False for row in rows),
                        "incomplete_frames": sum(not row["complete"] for row in rows)}
            for partition, rows in partitions.items()
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".paired-", dir=out.parent) as work:
        stage = Path(work) / "result"
        for partition, subset in partitions.items():
            jsonl_dump(stage / f"{partition}.jsonl", subset)
        jsonl_dump(stage / "split.jsonl", combined)
        jsonl_dump(stage / "pairs.jsonl", pairs)
        jsonl_dump(stage / "train_test_label_conflicts.jsonl", conflicts)
        jsonl_dump(stage / "image_cards.jsonl", cards)
        json_dump(stage / "split_summary.json", summary)
        stage.rename(out)
    print(f"配对 {len(captures)} 个拍摄时刻，三个集合各有 {len(captures)} 帧 → {out}")
