"""按同一拍摄时刻的不同处理版本构建配对实验。"""

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from .storage import json_dump, jsonl_dump, jsonl_read


PAIRED_MODE = "paired_by_version"
ALL_VERSIONS_MODE = "paired_all_versions"
RANDOM_CAPTURE_MODE = "paired_random_within_capture"
RANDOM_IMAGE_MODE = "paired_random_by_image"
PAIRED_MODES = frozenset((PAIRED_MODE, ALL_VERSIONS_MODE, RANDOM_CAPTURE_MODE, RANDOM_IMAGE_MODE))
PARTITION_VERSIONS = {"train": ("c",), "val": ("h",), "test": ("r",)}
ALL_PARTITION_VERSIONS = {"train": ("c", "h", "plain", "m"), "test": ("r",)}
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


def _version_layout(mode):
    if mode not in PAIRED_MODES:
        raise ValueError(f"不支持的配对划分模式：{mode}")
    layout = ALL_PARTITION_VERSIONS if mode == ALL_VERSIONS_MODE else PARTITION_VERSIONS
    if mode in {RANDOM_CAPTURE_MODE, RANDOM_IMAGE_MODE}:
        versions = ALL_PARTITION_VERSIONS["train"] + ALL_PARTITION_VERSIONS["test"]
        layout = dict.fromkeys(PARTITION_VERSIONS, versions)
    required = {version for versions in layout.values() for version in versions} - {"m"}
    return layout, required


def validate_paired_splits(records):
    """检查实际文件版本、图片身份以及每个拍摄时刻的必需版本。"""
    if not records:
        raise ValueError("配对划分清单为空。")
    mode = records[0].get("split_mode")
    layout, required = _version_layout(mode)
    captures = defaultdict(dict)
    seen_images = set()
    for row in records:
        capture, version = _capture_and_version(row)
        if (row.get("split_mode") != mode or version not in layout.get(row.get("split"), ())
                or row.get("variant") != version or row.get("capture_id") != capture
                or row.get("group_id") != capture):
            raise ValueError(f"配对模式字段或版本与划分不符：{row['frame_id']}")
        if version in captures[capture]:
            raise ValueError(f"同一时刻的版本有重复记录：{capture} {version}")
        if row["sha256"] in seen_images:
            raise ValueError(f"配对数据包含重复原图哈希：{row['frame_id']}")
        captures[capture][version] = row["split"]
        seen_images.add(row["sha256"])
    for capture, versions in captures.items():
        if not required <= versions.keys():
            raise ValueError(f"时刻 {capture} 缺少必要版本：{', '.join(sorted(required - versions))}")
        if mode == RANDOM_CAPTURE_MODE:
            counts = Counter(versions.values())
            if counts != {"train": len(versions) - 2, "val": 1, "test": 1}:
                raise ValueError(f"时刻 {capture} 的随机划分必须各留一张给验证和测试。")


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

    used_negatives = set()
    for index in range(max(len(positives), len(negatives))):
        query_row, query = positives[index % len(positives)]
        negative_index, (negative_row, negative) = _different_capture(
            negatives, index, {query_row["capture_id"]})
        used_negatives.add(negative_index)
        yield _paired_comparison(positives, index, query_row, query, negative_row, negative)
    for index, (negative_row, negative) in enumerate(negatives):
        if index not in used_negatives:
            _, (query_row, query) = _different_capture(positives, index, {negative_row["capture_id"]})
            yield _paired_comparison(positives, index, query_row, query, negative_row, negative)


def _different_capture(pool, start, excluded):
    for offset in range(len(pool)):
        index = (start + offset) % len(pool)
        item = pool[index]
        if item[0]["capture_id"] not in excluded:
            return index, item
    raise ValueError("无法为配对选择不同拍摄时刻的样本。")


def _paired_comparison(positives, index, query_row, query, negative_row, negative):
    # 从列表另一半找同类正例，并排除查询和反例的拍摄时刻。
    _, (positive_row, positive) = _different_capture(
        positives, index + len(positives) // 2, {query_row["capture_id"], negative_row["capture_id"]})
    return query_row, query, positive_row, positive, negative_row, negative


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


def split_by_version(source: Path, image_cards: Path, out: Path, *, all_versions: bool = False,
                     random_within_capture: bool = False, seed: int = 42):
    """生成固定版本配对，或在每个时刻内随机留出验证和测试。"""
    from .dataset import load_splits

    if out.exists():
        raise FileExistsError(out)
    if all_versions and random_within_capture:
        raise ValueError("全部版本二分和时刻内随机三分不能同时使用。")
    mode = ALL_VERSIONS_MODE if all_versions else PAIRED_MODE
    if random_within_capture:
        mode = RANDOM_CAPTURE_MODE
    layout, required = _version_layout(mode)
    source_rows = load_splits(source)
    captures = defaultdict(dict)
    input_versions = Counter()
    for row in source_rows:
        capture, version = _capture_and_version(row)
        if version in captures[capture]:
            raise ValueError(f"时间戳版本出现重复：{capture} {version}")
        captures[capture][version] = row
        input_versions[version] += 1

    partitions = {partition: [] for partition in layout}
    multiple_train_versions = all_versions or random_within_capture
    pairs, conflicts = [], []
    for capture, versions in sorted(captures.items()):
        if not required <= versions.keys():
            raise ValueError(f"时刻 {capture} 缺少必要版本：{', '.join(sorted(required - versions.keys()))}")
        assignments = layout
        if random_within_capture:
            shuffled = sorted(versions)
            random.Random(f"{seed}:{capture}").shuffle(shuffled)
            assignments = {"train": shuffled[2:], "val": shuffled[:1], "test": shuffled[1:2]}
        pair = {"capture_id": capture}
        for partition, assigned_versions in assignments.items():
            members = []
            for version in assigned_versions:
                if version not in versions:  # m_ 是部分时刻才有的版本。
                    continue
                row = {**versions[version], "split_mode": mode, "capture_id": capture,
                       "variant": version, "split": partition, "group_id": capture}
                _resolve_record_paths(row, source.parent)
                partitions[partition].append(row)
                members.append({key: row[key] for key in ("frame_id", "source_filename", "image", "sha256",
                                                         "variant", "source_user_is_vortex", "source_annotation",
                                                         "complete")})
            pair[partition] = members if multiple_train_versions and partition == "train" else members[0]
        pairs.append(pair)
        training = pair["train"] if multiple_train_versions else [pair["train"]]
        if any(member["source_user_is_vortex"] != pair["test"]["source_user_is_vortex"] for member in training):
            conflicts.append(pair)

    combined = [row for rows in partitions.values() for row in rows]
    if multiple_train_versions and len(combined) != len(source_rows):
        raise ValueError("全部版本模式有未分配的输入图像。")
    validate_paired_splits(combined)
    cards = _paired_image_cards(image_cards, {row["sha256"] for row in partitions["train"]})
    summary = {
        "split_mode": mode,
        "source_manifest": str(source.resolve()),
        "capture_count": len(captures),
        "source_frames": len(source_rows),
        "input_versions": dict(sorted(input_versions.items())),
        "unassigned_versions": {v: n for v, n in sorted(input_versions.items())
                                if not any(v in versions for versions in layout.values())},
        "train_test_label_conflicts": len(conflicts),
        "train_test_label_consistent": len(captures) - len(conflicts),
        "training_image_cards": len(cards),
        "partitions": {
            partition: {"versions": list(layout[partition]), "frames": len(rows),
                        "vortex_frames": sum(row["source_user_is_vortex"] is True for row in rows),
                        "non_vortex_frames": sum(row["source_user_is_vortex"] is False for row in rows),
                        "incomplete_frames": sum(not row["complete"] for row in rows)}
            for partition, rows in partitions.items()
        },
    }
    if random_within_capture:
        summary["split_seed"] = seed
        for partition, rows in partitions.items():
            summary["partitions"][partition]["version_counts"] = dict(Counter(row["variant"] for row in rows))
    elif not all_versions:
        for partition, versions in layout.items():
            summary["partitions"][partition]["version"] = versions[0]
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
    counts = {partition: len(rows) for partition, rows in partitions.items()}
    print(f"配对 {len(captures)} 个拍摄时刻，各集合帧数 {counts} → {out}")
