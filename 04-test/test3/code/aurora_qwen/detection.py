"""单图与批量检测任务，统一处理参考日期范围与结果清单。"""

from dataclasses import replace
from pathlib import Path

from .knowledge import read_event_map
from .pipeline import RunOptions, run_image
from .storage import json_dump, jsonl_read


def options_for(args, allowed_dates=None):
    return RunOptions(branches=args.branches, knowledge=args.knowledge, verify=not args.no_verify,
                      static_phrase=args.static_phrase, geometry_only_tiles=args.geometry_only_tiles,
                      embedding_adapter=args.embedding_adapter,
                      projection=args.projection, instruct_adapter=args.instruct_adapter,
                      exclude_dates=tuple(args.exclude_date), allowed_dates=allowed_dates,
                      date=getattr(args, "date", None), event=getattr(args, "event", None))


def reference_policy(manifest: Path | None, events: dict, image_cards: Path | None = None):
    if not manifest:
        return None, events
    from .dataset import load_splits
    records = load_splits(manifest)
    dates = frozenset(row["date"] for row in records if row["split"] == "train")
    if not dates:
        raise ValueError("参考清单没有训练日期。")
    from .paired_splits import PAIRED_MODES
    if image_cards is not None and records[0].get("split_mode") in PAIRED_MODES:
        train_hashes = {row["sha256"] for row in records if row["split"] == "train"}
        for card in jsonl_read(image_cards):
            if card.get("source_sha256") not in train_hashes:
                raise ValueError(f"配对实验的图像卡须来自训练版本：{card.get('id')}。请使用配对划分导出的图像卡索引。")
    combined = dict(events)
    for row in records:
        old = combined.setdefault(row["date"], row["event_id"])
        if old != row["event_id"]:
            # 日期存在多个事件时，切分已将其绑定；不覆盖显式观测映射。
            combined[row["date"]] = events.get(row["date"], old)
    return dates, combined


def run_detection(args, cfg):
    manifest = args.manifest if args.command == "detect-batch" else args.reference_split
    image_cards = cfg.paths["image_cards"] if args.knowledge != "none" else None
    dates, events = reference_policy(manifest, read_event_map(args.event_map), image_cards)
    options = options_for(args, dates)
    if args.command == "detect":
        result = run_image(args.image, args.out, cfg, options, events)
        print(f"输出 {len(result['detections'])} 个框 → {args.out / '05_result.json'}")
        return
    from .dataset import load_splits
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit 必须大于零。")
    records = [row for row in load_splits(manifest) if row["split"] == args.split]
    if not records:
        raise ValueError(f"清单中没有 {args.split} 样本。")
    args.out.mkdir(parents=True, exist_ok=False)
    completed = []
    for row in records[:args.limit]:
        run_image(Path(row["image"]), args.out / row["frame_id"], cfg,
                  replace(options, date=row["date"], event=row["event_id"]), events)
        completed.append(row["frame_id"])
        json_dump(args.out / "batch.json", {"split": args.split, "completed": completed})
        print(f"完成 {row['frame_id']}", flush=True)
