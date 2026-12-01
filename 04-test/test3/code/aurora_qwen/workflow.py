"""从项目配置规划任务、检查文件并按依赖顺序执行。"""

from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

from .commands import execute
from .config import Config
from .training_options import OPTIMIZER_DEFAULTS, training_settings


TRAINING = {
    "train-embedding": ("embedding_training", "embedding", "adapter"),
    "train-instruct": ("instruct_training", "instruct", "adapter"),
    "train-projection": ("projection_training", "projection", "projection.npz"),
}
TRAINING_OPTIONS = {
    "epochs", "lr", "rank", "max_steps", "seed", "grad_accum", "micro_batch_size",
    "save_every_epochs", "save_every_steps", *OPTIMIZER_DEFAULTS,
}
SUPPORTED_STEPS = {
    "import-manual-labels", "split-data", "split-by-version", "prepare-training", *TRAINING,
    "detect", "detect-batch", "evaluate", "evaluate-retrieval", "bootstrap-review", "queue-candidates",
}


@dataclass
class Step:
    args: Namespace
    inputs: tuple[Path, ...]
    directories: tuple[Path, ...]
    products: tuple[Path, ...]


def _path(section, key, base):
    value = section.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{key} 请填写文件路径，留空时用空字符串。")
    return (base / value).resolve() if value else None


def _int(section, key, minimum):
    value = section[key]
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} 必须是大于或等于 {minimum} 的整数。")
    return value


def _choice(section, key, choices):
    value = section[key]
    if value not in choices:
        raise ValueError(f"{key} 可选值为 {'、'.join(choices)}。")
    return value


def _flag(section, key):
    value = section[key]
    if type(value) is not bool:
        raise ValueError(f"{key} 请填写 true 或 false。")
    return value


def _training_step(cfg, name, root, train_file):
    section_name, folder, product = TRAINING[name]
    section = cfg.workflow[section_name]
    base = cfg.file.parent
    dataset = _path(section, "dataset", base) or train_file
    resume = _path(section, "resume_from", base)
    adapter = _path(section, "embedding_adapter", base)
    unknown = section.keys() - TRAINING_OPTIONS - {"dataset", "resume_from", "embedding_adapter"}
    if unknown:
        raise ValueError(f"[{section_name}] 有未识别的参数：{', '.join(sorted(unknown))}")
    options = {key: section[key] for key in TRAINING_OPTIONS if key in section}
    args = Namespace(command=name, dataset=dataset, out=root / folder, resume_from=resume,
                     embedding_adapter=adapter, **options)
    checkpoint = None
    if resume:
        from .checkpoints import read_checkpoint
        checkpoint = read_checkpoint(resume)
    training_settings(Namespace(**vars(args)), checkpoint)
    model = cfg.paths["instruct" if name == "train-instruct" else "embedding"]
    directories = tuple(path for path in (model, resume, adapter) if path is not None)
    return Step(args, (dataset,), directories, (args.out, args.out / product))


def project_plan(cfg: Config) -> list[Step]:
    settings = cfg.workflow
    if settings is None:
        raise ValueError("缺少项目工作流配置，请使用 项目配置.toml。")
    run = settings["run"]
    steps = run.get("steps")
    if (not isinstance(steps, list) or not steps
            or any(not isinstance(step, str) or step not in SUPPORTED_STEPS for step in steps)
            or len(set(steps)) != len(steps)):
        raise ValueError("[run].steps 请填写已支持且不重复的步骤名称。")
    base = cfg.file.parent
    root = _path(run, "output_dir", base)
    if root is None:
        raise ValueError("请填写 [run].output_dir。")
    if root.exists() and not root.is_dir():
        raise NotADirectoryError(f"[run].output_dir 需要填写目录：{root}")
    data = settings["data"]
    all_versions = _flag(data, "paired_all_versions") if "paired_all_versions" in data else False
    detection = settings["detection"]
    evaluation = settings["evaluation"]
    artifacts = settings["artifacts"]
    annotations = _path(data, "annotations", base)
    shape_kb = _path(data, "shape_kb", base)
    event_map = _path(data, "event_map", base)
    reviews = _path(data, "reviews", base) or root / "reviews.jsonl"
    manifest = _path(data, "split_manifest", base) or root / "split.jsonl"
    split = _choice(detection, "batch_split", ("train", "val", "test"))
    batch_out = root / f"batch_{split}"
    prepared = root / "prepared"
    if annotations and root.is_relative_to(annotations):
        raise ValueError("输出目录需位于原始标注数据目录之外。")

    def artifact(key, stage, relative_path, produced):
        override = _path(artifacts, key, base)
        candidate = root / relative_path
        if override is not None:
            return override
        if _flag(artifacts, f"use_run_{key}") and (stage in produced or candidate.exists()):
            return candidate
        return None

    plan = []
    completed = set()
    for name in steps:
        inputs, directories, products = (), (), ()
        match name:
            case "import-manual-labels":
                if annotations is None:
                    raise ValueError("导入原数据时请填写 [data].annotations。")
                directories = (annotations,) if shape_kb is None else (annotations, shape_kb)
                args = dict(annotations=annotations, shape_kb=shape_kb, out=root / "reviews.jsonl",
                            seed=_int(data, "crop_seed", 0), workers=_int(data, "import_workers", 1))
            case "split-data":
                args = dict(reviews=reviews, out=root / "split.jsonl", event_map=event_map,
                            night_proxy=_flag(data, "night_proxy"), seed=_int(data, "split_seed", 0),
                            held_out_fraction=data["held_out_fraction"])
                fraction = args["held_out_fraction"]
                if type(fraction) not in (int, float) or not 0 < fraction < 0.5:
                    raise ValueError("[data].held_out_fraction 必须在 0 和 0.5 之间。")
                inputs = (reviews, event_map) if event_map else (reviews,)
            case "split-by-version":
                paired_source = _path(data, "paired_source", base)
                paired_cards = _path(data, "paired_source_image_cards", base)
                if paired_source is None or paired_cards is None:
                    raise ValueError("配对划分需提供 [data].paired_source 和 paired_source_image_cards。")
                paired_out = root / "paired"
                inputs = (paired_source, paired_cards)
                products = (paired_out / "split.jsonl", paired_out / "image_cards.jsonl")
                args = dict(manifest=paired_source, image_cards=paired_cards, out=paired_out, all_versions=all_versions)
            case "prepare-training":
                include_test = _flag(data, "include_test_embedding")
                inputs = (manifest,)
                training_partitions = ("train",) if all_versions else ("train", "val")
                products = tuple(prepared / f"{part}_{kind}.jsonl" for part in training_partitions
                                 for kind in ("embedding", "instruct"))
                if include_test:
                    products += (prepared / "test_embedding.jsonl",)
                args = dict(manifest=manifest, out=prepared, include_test_embedding=include_test)
            case "train-embedding" | "train-instruct" | "train-projection":
                kind = "instruct" if name == "train-instruct" else "embedding"
                plan.append(_training_step(cfg, name, root, prepared / f"train_{kind}.jsonl"))
                completed.add(name)
                continue
            case "bootstrap-review":
                if annotations is None:
                    raise ValueError("导出人工复核时请填写 [data].annotations。")
                directories = (annotations,)
                hints = _path(settings["review"], "hints", base)
                inputs = (hints,) if hints else ()
                args = dict(annotations=annotations, hints=hints, out=root / "reviews_pending.jsonl")
            case "queue-candidates":
                review = settings["review"]
                source = _path(review, "queue_source", base) or manifest
                runs = _path(review, "candidate_runs", base) or batch_out
                inputs, directories = (source,), (runs,)
                args = dict(reviews=source, runs=runs, top_k=_int(review, "top_k", 1),
                            out=root / "reviews_queued.jsonl")
            case "evaluate":
                runs = _path(evaluation, "detection_runs", base) or batch_out
                inputs, directories = (manifest,), (runs,)
                args = dict(manifest=manifest, runs=runs, split=split,
                            top_k=_int(evaluation, "top_k", 1), out=root / f"localization_{split}.json")
            case "evaluate-retrieval" | "detect" | "detect-batch":
                embedding = artifact("embedding_adapter", "train-embedding", "embedding/adapter", completed)
                projection = artifact("projection", "train-projection", "projection/projection.npz", completed)
                if name == "evaluate-retrieval":
                    partition = _choice(evaluation, "retrieval_split", ("val", "test"))
                    dataset = (_path(evaluation, f"retrieval_{partition}", base)
                               or prepared / f"{partition}_embedding.jsonl")
                    inputs = tuple(path for path in (dataset, projection) if path is not None)
                    directories = tuple(path for path in (cfg.paths["embedding"], embedding) if path is not None)
                    args = dict(dataset=dataset, embedding_adapter=embedding, projection=projection,
                                out=root / f"retrieval_{partition}.json")
                else:
                    args, inputs, directories = _detection_step(
                        cfg, name, root, split, batch_out, manifest, event_map, embedding, projection,
                        artifact("instruct_adapter", "train-instruct", "instruct/adapter", completed))
        plan.append(Step(Namespace(command=name, **args), inputs, directories, (args["out"], *products)))
        completed.add(name)
    return plan


def _detection_step(cfg, name, root, split, batch_out, manifest, event_map, embedding, projection, instruct):
    section = cfg.workflow["detection"]
    base = cfg.file.parent
    branches = _choice(section, "branches", ("both", "qwen", "dino"))
    knowledge = _choice(section, "knowledge", ("dynamic", "fixed", "none"))
    verify = _flag(section, "verify")
    static = _flag(section, "static_phrase")
    exclude_dates = section["exclude_dates"]
    if not isinstance(exclude_dates, list) or any(
            not isinstance(date, str) or len(date) != 8 or not date.isdecimal() for date in exclude_dates):
        raise ValueError("[detection].exclude_dates 请填写 YYYYMMDD 格式的字符串列表。")
    use_instruct = verify or branches != "dino" or not static
    directories = []
    inputs = [event_map] if event_map else []
    if branches != "qwen":
        directories.append(cfg.paths["dino"])
    if use_instruct:
        directories.extend(path for path in (cfg.paths["instruct"], instruct) if path is not None)
        if knowledge != "none":
            inputs.extend((cfg.paths["image_cards"], *cfg.paths["text_cards"]))
        if knowledge == "dynamic":
            directories.extend(path for path in (cfg.paths["embedding"], embedding) if path is not None)
            if projection:
                inputs.append(projection)
    args = dict(branches=branches, knowledge=knowledge, no_verify=not verify, static_phrase=static,
                geometry_only_tiles=_flag(section, "geometry_only_tiles"), embedding_adapter=embedding,
                instruct_adapter=instruct, projection=projection, event_map=event_map,
                exclude_date=exclude_dates)
    if name == "detect":
        image = _path(section, "image", base)
        if image is None:
            raise ValueError("单图检测时请填写 [detection].image。")
        reference = _path(section, "reference_split", base)
        inputs.extend(path for path in (image, reference) if path is not None)
        args.update(image=image, reference_split=reference, date=section["date"] or None,
                    event=section["event"] or None, out=root / "detect_one")
    else:
        inputs.append(manifest)
        args.update(manifest=manifest, split=split, limit=_int(section, "batch_limit", 0) or None, out=batch_out)
    return args, tuple(inputs), tuple(directories)


def run_project(cfg: Config, *, check: bool):
    plan = project_plan(cfg)
    earlier_products = set()
    for step in plan:
        name = step.args.command
        for paths, check_path in ((step.inputs, Path.is_file), (step.directories, Path.is_dir)):
            for path in paths:
                if path not in earlier_products and not check_path(path):
                    raise FileNotFoundError(f"{name} 的输入缺失或类型错误：{path}")
        if step.args.out.exists():
            raise FileExistsError(f"{name} 的输出已存在：{step.args.out}。请调整 [run].output_dir 或 steps。")
        earlier_products.update(step.products)
    for step in plan:
        print(f"{step.args.command} → {step.args.out}", flush=True)
        if not check:
            execute(step.args, cfg)
    if check:
        print(f"通过路径检查，共 {len(plan)} 个步骤。")
