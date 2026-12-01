"""训练参数归一化，支持配置、命令行和续训继承。"""

from math import cos, isfinite, pi
from pathlib import Path


OPTIMIZER_DEFAULTS = {
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "contrastive_temperature": 0.10,
    "lora_alpha_multiplier": 2,
    "lora_dropout": 0.05,
    "projection_init_std": 0.015,
    "projection_regularization": 0.01,
    "lr_schedule": "constant",
    "warmup_steps": 0,
    "min_lr": 0.0,
}


def step_learning_rate(args, step: int, schedule_steps: int) -> float:
    warmup = getattr(args, "warmup_steps", 0)
    if step <= warmup:
        return args.lr * step / warmup
    if getattr(args, "lr_schedule", "constant") == "constant":
        return args.lr
    start = max(1, warmup)
    progress = min(1.0, (step - start) / max(1, schedule_steps - start))
    return args.min_lr + (args.lr - args.min_lr) * (1 + cos(pi * progress)) / 2


def training_settings(args, checkpoint=None):
    """未显式传入的参数沿用上次设置，轮数与步数表示从开始累计的预算。"""
    projection = args.command == "train-projection"
    inherited = checkpoint.progress["run"] if checkpoint else {}
    if checkpoint and inherited["command"] != args.command:
        raise ValueError("续训命令必须与原训练类型相同。")
    defaults = {"rank": 8, "seed": 42, "lr": 5e-3 if projection else 5e-5,
                "grad_accum": 1 if projection else 4, "micro_batch_size": 1, "embedding_adapter": None,
                **OPTIMIZER_DEFAULTS}
    for name, default in defaults.items():
        value = getattr(args, name, None)
        if name == "embedding_adapter" and value is not None:
            value = str(value.resolve())
        if value is None:
            value = inherited.get(name, default)
        setattr(args, name, value)
    epochs = getattr(args, "epochs", None)
    caps = {"epochs": inherited.get("epochs", 1),
            "max_steps": inherited.get("max_steps", 0) if epochs is None else 0,
            "save_every_epochs": inherited.get("save_every_epochs", 2),
            "save_every_steps": inherited.get("save_every_steps", 0)}
    for name, default in caps.items():
        if getattr(args, name, None) is None:
            setattr(args, name, default)
    if args.embedding_adapter is not None:
        args.embedding_adapter = Path(args.embedding_adapter)
    for key in ("epochs", "rank", "grad_accum", "micro_batch_size", "lora_alpha_multiplier",
                "max_steps", "save_every_epochs", "save_every_steps", "warmup_steps"):
        value = getattr(args, key)
        minimum = 0 if key in {"max_steps", "save_every_epochs", "save_every_steps", "warmup_steps"} else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} 必须是大于或等于 {minimum} 的整数。")
    if type(args.seed) is not int:
        raise ValueError("seed 必须是整数。")
    for key in ("lr", "weight_decay", "max_grad_norm", "contrastive_temperature",
                "lora_dropout", "projection_init_std", "projection_regularization", "min_lr"):
        value = getattr(args, key)
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"{key} 必须是有限的非负数。")
    if not all((args.lr, args.max_grad_norm, args.contrastive_temperature, args.projection_init_std)):
        raise ValueError("lr、max_grad_norm、contrastive_temperature、projection_init_std 必须大于 0。")
    if args.lr_schedule not in ("constant", "cosine") or args.min_lr > args.lr:
        raise ValueError("lr_schedule 须为 constant 或 cosine，且 min_lr 不能超过 lr。")
    if args.lora_dropout >= 1:
        raise ValueError("lora_dropout 必须小于 1。")
    if args.embedding_adapter and not projection:
        raise ValueError("--embedding-adapter 只用于冻结已有 LoRA 后训练投影。")
    if args.grad_accum % args.micro_batch_size:
        raise ValueError("每个优化步的累计记录数必须是单次批大小的整数倍。")
    if args.micro_batch_size > 1 and args.command == "train-projection":
        raise ValueError("投影训练当前只支持逐条处理记录。")
