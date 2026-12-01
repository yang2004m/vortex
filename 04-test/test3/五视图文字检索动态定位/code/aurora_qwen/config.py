"""加载运行配置。数据流：TOML → 校验 → 已解析的模型及数据路径。"""

from dataclasses import dataclass
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # Qwen_Model_Kit 自带 Python 3.10。
    import tomli as tomllib

PACKAGE = Path(__file__).resolve().parent
WORKSPACE = PACKAGE.parent
PROJECT_CONFIG = WORKSPACE / "项目配置.toml"


@dataclass(frozen=True)
class Config:
    file: Path
    paths: dict
    models: dict
    inference: dict
    retrieval: dict
    workflow: dict | None = None


def load_config(path: Path = PACKAGE / "config.toml") -> Config:
    path = path.resolve()
    with path.open("rb") as handle:
        values = tomllib.load(handle)
    paths = {
        key: [(path.parent / item).resolve() for item in value]
        if isinstance(value, list) else (path.parent / value).resolve()
        for key, value in values["paths"].items()
    }
    models = values["models"]
    quantization = models.get("quantization", True)
    if type(quantization) is not bool:
        raise ValueError("[models].quantization 必须为布尔值。")
    if not quantization:
        models = {**models, "instruct_4bit": False, "embedding_8bit": False}
    inference = values["inference"]
    scales, quotas = inference["scales"], inference["tiles_per_scale"]
    if (not scales or len(scales) != len(quotas) or len(set(scales)) != len(scales)
            or 1.0 not in scales or any(not 0 < scale <= 1 for scale in scales)
            or any(not isinstance(quota, int) or quota <= 0 for quota in quotas)):
        raise ValueError("切块尺度必须唯一并包含 1.0，每个尺度需要正整数预算。")
    if not 0 <= inference["overlap"] < 1 or not 0 < inference["nms_iou"] <= 1:
        raise ValueError("切块重叠或 NMS 设置超出范围。")
    for key in ("verify_top", "qwen_top_per_tile", "dino_top_per_tile"):
        if not isinstance(inference[key], int) or inference[key] < 1:
            raise ValueError(f"{key} 必须为正整数。")
    if inference["context_padding"] < 0 or not 0 <= inference["large_box_weight"] < 1:
        raise ValueError("上下文扩边或大框权重超出范围。")
    if inference.get("location_protocol", "legacy") not in {"legacy", "nested"}:
        raise ValueError("location_protocol 必须为 legacy 或 nested。")
    if type(inference.get("repair_flat_box", False)) is not bool:
        raise ValueError("repair_flat_box 必须为布尔值。")
    if inference.get("candidate_ranking", "legacy") not in {"legacy", "consensus"}:
        raise ValueError("candidate_ranking 必须为 legacy 或 consensus。")
    if any(not isinstance(n, int) or n < 0 for n in values["retrieval"].values()):
        raise ValueError("检索预算必须为非负整数。")
    workflow = values if "run" in values else None
    if workflow is not None:
        for key in ("image_side", "reference_side", "max_new_tokens", "embedding_batch_size", "dino_side"):
            value = models.get(key)
            if type(value) is not int or value < 1:
                raise ValueError(f"[models].{key} 必须是正整数。")
        if not 0 <= inference.get("tight_view_weight", 0.7) <= 1:
            raise ValueError("[inference].tight_view_weight 必须在 0 到 1 之间。")
        for key in ("tile_context_padding", "tile_overlap_penalty"):
            if key in inference and not 0 <= inference[key] < 1:
                raise ValueError(f"[inference].{key} 必须在 [0, 1) 内。")
    return Config(path, paths, models, inference, values["retrieval"], workflow)
