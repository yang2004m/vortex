"""命令入口。流程：解析任务 → 调用推理、数据准备、训练或评估模块。"""

import argparse
from dataclasses import replace
from pathlib import Path

from .config import PACKAGE, load_config
from .knowledge import read_event_map
from .pipeline import RunOptions, run_image
from .storage import json_dump


def detection_arguments(parser):
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--branches", choices=("both", "qwen", "dino"), default="both")
    parser.add_argument("--knowledge", choices=("dynamic", "fixed", "none"), default="dynamic")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--static-phrase", action="store_true")
    parser.add_argument("--geometry-only-tiles", action="store_true", help="固定选窗策略，用于检索消融")
    parser.add_argument("--embedding-adapter", type=Path)
    parser.add_argument("--instruct-adapter", type=Path)
    parser.add_argument("--projection", type=Path)
    parser.add_argument("--event-map", type=Path, help="YYYYMMDD 到 event_id 的 JSON 对象")
    parser.add_argument("--exclude-date", action="append", default=[])


def make_parser():
    parser = argparse.ArgumentParser(prog="python -m aurora_qwen", description=__doc__)
    parser.add_argument("--config", type=Path, default=PACKAGE / "config.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    self_test = commands.add_parser("self-test", help="运行坐标、检索过滤、数据分组及流程回归检查")
    self_test.add_argument("--lora-interface", action="store_true", help="额外检查两个 Qwen 的 LoRA 接口")
    diagrams = commands.add_parser("draw-flowcharts", help="重建系统算法图的 SVG 与 PNG")
    diagrams.add_argument("--out", type=Path, default=PACKAGE / "figures")
    picture = commands.add_parser("detect", help="处理一张图片")
    detection_arguments(picture)
    picture.add_argument("image", type=Path)
    picture.add_argument("--date")
    picture.add_argument("--event")
    picture.add_argument("--reference-split", type=Path, help="正式实验用训练日期白名单")
    batch = commands.add_parser("detect-batch", help="按已分组清单运行，并限制图像参考来自训练日期")
    detection_arguments(batch)
    batch.add_argument("manifest", type=Path)
    batch.add_argument("--split", choices=("train", "val", "test"), default="test")
    batch.add_argument("--limit", type=int)

    bootstrap = commands.add_parser("bootstrap-review", help="导出待人工复核的现有框")
    bootstrap.add_argument("--annotations", type=Path, required=True)
    bootstrap.add_argument("--hints", type=Path)
    bootstrap.add_argument("--out", type=Path, required=True)
    queue = commands.add_parser("queue-candidates", help="把实际模型候选加入人工复核清单")
    queue.add_argument("reviews", type=Path)
    queue.add_argument("runs", type=Path)
    queue.add_argument("--top-k", type=int, default=8)
    queue.add_argument("--out", type=Path, required=True)
    split = commands.add_parser("split-data", help="按事件、日期和原图哈希分组")
    split.add_argument("reviews", type=Path)
    split.add_argument("--event-map", type=Path)
    split.add_argument("--night-proxy", action="store_true", help="开发用，以文件名日期补缺失事件")
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--out", type=Path, required=True)
    prepare = commands.add_parser("prepare-training", help="导出 Instruct 任务与图像、图文对比样本")
    prepare.add_argument("manifest", type=Path)
    prepare.add_argument("--out", type=Path, required=True)

    for name in ("train-projection", "train-embedding", "train-instruct"):
        train = commands.add_parser(name, help={
            "train-projection": "训练冻结 Embedding 的残差投影",
            "train-embedding": "用对比目标训练 Embedding LoRA",
            "train-instruct": "用定位和证据复核任务训练 Instruct LoRA",
        }[name])
        train.add_argument("dataset", type=Path)
        train.add_argument("--out", type=Path, required=True)
        train.add_argument("--epochs", type=int, help="从初始训练开始累计的总轮数，默认 1")
        train.add_argument("--lr", type=float)
        train.add_argument("--rank", type=int, help="低秩适配的秩，默认 8")
        train.add_argument("--max-steps", type=int, help="累计优化步上限，0 表示按轮数训练")
        train.add_argument("--seed", type=int, help="随机种子，默认 42")
        train.add_argument("--resume-from", type=Path, help="完整检查点目录或上一段训练的输出目录")
        train.add_argument("--save-every-epochs", type=int, help="每 N 轮保存，默认 2，0 关闭")
        train.add_argument("--save-every-steps", type=int, help="每 N 个优化步保存，默认 0")
        train.add_argument("--embedding-adapter", type=Path,
                           help="仅 train-projection 使用，指定打算冻结的 Embedding LoRA")
        if name != "train-projection":
            train.add_argument("--grad-accum", type=int, help="每个优化步累积的样本数，默认 4")
        if name == "train-instruct":
            train.add_argument("--micro-batch-size", type=int,
                               help="单次前向和反向并行处理的记录数，默认 1")
    evaluate = commands.add_parser("evaluate", help="计算独立划分的人工形态定位指标")
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("runs", type=Path)
    evaluate.add_argument("--split", choices=("train", "val", "test"), default="test")
    evaluate.add_argument("--top-k", type=int, default=8)
    evaluate.add_argument("--out", type=Path, required=True)
    retrieval = commands.add_parser("evaluate-retrieval", help="对照冻结与适配的图搜图、图搜文排序")
    retrieval.add_argument("dataset", type=Path)
    retrieval.add_argument("--out", type=Path, required=True)
    retrieval.add_argument("--embedding-adapter", type=Path)
    retrieval.add_argument("--projection", type=Path)
    return parser


def options_for(args, allowed_dates=None):
    return RunOptions(branches=args.branches, knowledge=args.knowledge, verify=not args.no_verify,
                      static_phrase=args.static_phrase, geometry_only_tiles=args.geometry_only_tiles,
                      embedding_adapter=args.embedding_adapter,
                      projection=args.projection, instruct_adapter=args.instruct_adapter,
                      exclude_dates=tuple(args.exclude_date), allowed_dates=allowed_dates,
                      date=getattr(args, "date", None), event=getattr(args, "event", None))


def reference_policy(manifest: Path | None, events: dict):
    if not manifest:
        return None, events
    from .dataset import load_splits
    records = load_splits(manifest)
    dates = frozenset(row["date"] for row in records if row["split"] == "train")
    if not dates:
        raise ValueError("参考清单没有训练日期。")
    combined = dict(events)
    for row in records:
        old = combined.setdefault(row["date"], row["event_id"])
        if old != row["event_id"]:
            # 日期存在多个事件时，切分已将其绑定；不覆盖显式观测映射。
            combined[row["date"]] = events.get(row["date"], old)
    return dates, combined


def run_detection(args, cfg):
    manifest = args.manifest if args.command == "detect-batch" else args.reference_split
    dates, events = reference_policy(manifest, read_event_map(args.event_map))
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


def main():
    args = make_parser().parse_args()
    cfg = load_config(args.config)
    command = args.command
    if command == "self-test":
        from .tests import run_tests
        run_tests(args.lora_interface)
    elif command == "draw-flowcharts":
        from .flowcharts import generate
        generate(args.out)
    elif command in {"detect", "detect-batch"}:
        run_detection(args, cfg)
    elif command == "bootstrap-review":
        from .dataset import bootstrap_reviews
        bootstrap_reviews(args.annotations, args.hints, args.out)
    elif command == "queue-candidates":
        from .dataset import queue_candidates
        queue_candidates(args.reviews, args.runs, args.out, args.top_k)
    elif command == "split-data":
        from .dataset import split_dataset
        split_dataset(args.reviews, args.out, read_event_map(args.event_map), args.night_proxy, args.seed)
    elif command == "prepare-training":
        from .dataset import prepare_training
        prepare_training(args.manifest, args.out, cfg)
    elif command == "evaluate":
        from .evaluation import evaluate
        evaluate(args.manifest, args.runs, args.split, args.top_k, args.out)
    elif command == "evaluate-retrieval":
        from .evaluation import evaluate_retrieval
        evaluate_retrieval(args, cfg)
    else:
        from .training import train
        train(args, cfg)


if __name__ == "__main__":
    main()
