"""断点续训。流程：完成优化步 → 原子发布状态与推理权重 → 恢复同一批次序列。"""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .storage import json_dump, json_read, jsonl_dump


FORMAT_VERSION = 1


@dataclass(frozen=True)
class Checkpoint:
    directory: Path
    progress: dict


def read_checkpoint(path: Path) -> Checkpoint:
    """可传单个检查点，也可传训练目录以选择最近一次完整提交。"""
    path = path.resolve()
    if (path / "checkpoints").is_dir():
        published = [entry for entry in (path / "checkpoints").glob("step-*")
                     if entry.name.removeprefix("step-").isdigit()
                     and (entry / "progress.json").is_file() and (entry / "training_state.pt").is_file()]
        if not published:
            raise ValueError(f"训练目录中没有已提交的续训检查点：{path}")
        path = max(published, key=lambda entry: int(entry.name.removeprefix("step-")))
    if not (path / "progress.json").is_file() or not (path / "training_state.pt").is_file():
        raise ValueError(f"缺少完整续训状态：{path}。请指定带 training_state.pt 的检查点或训练目录。")
    progress = json_read(path / "progress.json")
    if progress.get("version") != FORMAT_VERSION:
        raise ValueError("训练检查点版本不兼容。")
    return Checkpoint(path, progress)


def cuda_devices(named_parameters) -> list[int]:
    return sorted({parameter.device.index for parameter in named_parameters.values()
                   if parameter.is_cuda})


def restore(checkpoint: Checkpoint, named_parameters, optimizer) -> list[dict]:
    """只加载本项目保存的张量与基础类型，恢复完成优化步后的训练状态。"""
    state = torch.load(checkpoint.directory / "training_state.pt", map_location="cpu", weights_only=True)
    weights = state["trainable"]
    if list(weights) != list(named_parameters):
        raise ValueError("当前模型的可训练参数与检查点不一致。")
    if len(state["history"]) != checkpoint.progress["step"]:
        raise ValueError("检查点步数与优化历史不一致。")
    devices = cuda_devices(named_parameters)
    if len(state["cuda_rng"]) != len(devices):
        raise ValueError("续训使用的 CUDA 设备数量与检查点不一致。")
    with torch.no_grad():
        for name, parameter in named_parameters.items():
            saved = weights[name]
            if saved.shape != parameter.shape or saved.dtype != parameter.dtype:
                raise ValueError(f"参数尺寸或精度与检查点不一致：{name}")
            parameter.copy_(saved)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    for device, rng_state in zip(devices, state["cuda_rng"]):
        torch.cuda.set_rng_state(rng_state, device)
    return state["history"]


def publish(out: Path, progress: dict, named_parameters, optimizer, history, export) -> Path:
    """先写入同卷临时目录，全部写完后才发布正式目录供续训和评估。"""
    root = (out / "checkpoints").resolve()
    root.mkdir(exist_ok=True)
    target = (root / f"step-{progress['step']:08d}").resolve()
    with TemporaryDirectory(dir=root, prefix=".pending-") as temporary:
        staging = Path(temporary).resolve() / "checkpoint"
        if target.parent != root or not staging.is_relative_to(root):
            raise ValueError("检查点路径超出训练目录。")
        staging.mkdir()
        # 在导出推理权重之前捕获随机状态，确保保存本身不会改变下一步的随机序列。
        devices = cuda_devices(named_parameters)
        state = {
            "trainable": {name: parameter.detach().cpu() for name, parameter in named_parameters.items()},
            "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": [torch.cuda.get_rng_state(device) for device in devices],
            "history": history,
        }
        torch.save(state, staging / "training_state.pt")
        with torch.random.fork_rng(devices=devices):
            export(staging)
        jsonl_dump(staging / "loss.jsonl", history)
        json_dump(staging / "progress.json", {"version": FORMAT_VERSION, **progress})
        staging.rename(target)
    return target
