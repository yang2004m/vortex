"""命令入口。流程：解析任务 → 调用推理、数据准备、训练或评估模块。"""

import argparse
from pathlib import Path

from .config import PACKAGE, PROJECT_CONFIG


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
    parser.add_argument("--config", type=Path, help="指定 TOML 文件")
    commands = parser.add_subparsers(dest="command", required=True)
    project = commands.add_parser("run", help="按项目配置执行所选步骤")
    project.add_argument("--check", action="store_true", help="检查配置、输入和输出路径，不执行任务")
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
    manual = commands.add_parser("import-manual-labels", help="从原始人工正负标注生成复核清单")
    manual.add_argument("--annotations", type=Path, required=True)
    manual.add_argument("--shape-kb", type=Path, help="指定形态知识库，默认使用项目的 manual_shape_kb")
    manual.add_argument("--seed", type=int, default=20261126, help="非涡旋裁图随机种子")
    manual.add_argument("--out", type=Path, required=True)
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
    paired = commands.add_parser("split-by-version", help="按处理版本配对划分同一拍摄时刻")
    paired.add_argument("manifest", type=Path, help="已有的逐帧划分清单")
    paired.add_argument("--image-cards", type=Path, help="用于筛选训练卡片的原索引")
    version_modes = paired.add_mutually_exclusive_group()
    version_modes.add_argument("--all-versions", action="store_true", help="仅分训练和测试，r 用于测试，其余版本用于训练")
    version_modes.add_argument("--random-within-capture", action="store_true",
                               help="每个时刻的版本独立打乱，各留一张给验证和测试，其余用于训练")
    paired.add_argument("--seed", type=int, default=42, help="时刻内随机划分的种子")
    paired.add_argument("--out", type=Path, required=True)
    prepare = commands.add_parser("prepare-training", help="导出 Instruct 任务与图像、图文对比样本")
    prepare.add_argument("manifest", type=Path)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--include-test-embedding", action="store_true", help="另导出留出组的 Embedding 评估样本")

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
        train.add_argument("--lr-schedule", choices=("constant", "cosine"), help="预热后的学习率曲线，默认恒定")
        train.add_argument("--warmup-steps", type=int, help="线性预热的优化步数，默认 0")
        train.add_argument("--min-lr", type=float, help="余弦衰减的终点学习率，默认 0")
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


def main():
    parser = make_parser()
    args = parser.parse_args()
    from .commands import execute
    from .config import load_config

    if args.command == "run":
        from .workflow import run_project
        try:
            run_project(load_config(args.config or PROJECT_CONFIG), check=args.check)
        except (FileNotFoundError, FileExistsError, NotADirectoryError, KeyError, TypeError, ValueError) as error:
            if not args.check:
                raise
            parser.error(str(error))
    else:
        execute(args, load_config(args.config or PACKAGE / "config.toml"))


if __name__ == "__main__":
    main()
