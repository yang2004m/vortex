"""领域适配。流程：人工监督 → 对比学习或助手 SFT → 适配权重与损失记录。"""

from collections import Counter
from functools import lru_cache
import json
from math import ceil
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from .adapters import (Embedder, RETRIEVAL_INSTRUCTION, embedding_model_id, image_with_limit,
                       loaded, peft_module, qwen_core, render_request)
from .checkpoints import Checkpoint, publish, read_checkpoint, restore
from .geometry import pixel_box, wider
from .knowledge import Exclusions, read_cards
from .prompts import classify_request, evidence_review_request, locate_request, parse_object, verify_request
from .storage import (digest, json_dump, json_read, jsonl_dump, jsonl_read, model_stamp, open_rgb,
                      save_npz, stable_digest)
from .training_options import OPTIMIZER_DEFAULTS, step_learning_rate, training_settings


def _triplet_views(rows):
    result = []
    for row in rows:
        groups = [row.get(key) for key in ("query_group", "positive_group", "negative_group")]
        if not all(groups) or groups[0] in groups[1:]:
            raise ValueError("对比样本的匹配例和负例必须与查询来自不同分组。")
        for key in ("query", "positive", "negative"):
            value = row[key]
            if "image" in value:
                image = open_rgb(Path(value["image"]))
                box = pixel_box(value["box"], image.size)
                if box is None:
                    raise ValueError("对比样本裁剪框无效。")
                result.append({"image": image.crop(box)})
            elif isinstance(value.get("text"), str) and value["text"].strip():
                result.append({"text": value["text"]})
            else:
                raise ValueError("对比样本需要有效图片框或文字。")
    return result


def _contrastive(values: torch.Tensor, temperature: float = OPTIMIZER_DEFAULTS["contrastive_temperature"]) -> torch.Tensor:
    query, positive, negative = F.normalize(values.float(), dim=-1).unbind(dim=1)
    margin = (query * positive).sum(dim=-1) - (query * negative).sum(dim=-1)
    return F.softplus(-margin / temperature).mean()


def _loop(args, rows, parameters, loss_at, export, run, checkpoint, loss_batch=None):
    trainables = list(parameters.values())
    weight_decay = getattr(args, "weight_decay", OPTIMIZER_DEFAULTS["weight_decay"])
    max_grad_norm = getattr(args, "max_grad_norm", OPTIMIZER_DEFAULTS["max_grad_norm"])
    optimizer = torch.optim.AdamW(trainables, lr=args.lr, weight_decay=weight_decay)
    grad_accum = args.grad_accum
    micro_batch = getattr(args, "micro_batch_size", 1)
    first_epoch, first_record = 0, 0
    history = []
    if checkpoint:
        history = restore(checkpoint, parameters, optimizer)
        first_epoch = checkpoint.progress["next_epoch"]
        first_record = checkpoint.progress["next_record"]
    first_step = len(history) + 1
    order = list(range(len(rows)))
    generator = random.Random(args.seed)
    total_steps = args.epochs * ceil(len(rows) / grad_accum)
    schedule_steps = run.get("lr_schedule_steps", total_steps)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    for epoch in range(args.epochs):
        # 重放各轮的排列，重新进入中断时的同一个样本位置。
        generator.shuffle(order)
        if epoch < first_epoch:
            continue
        offset = first_record if epoch == first_epoch else 0
        for start in range(offset, len(order), grad_accum):
            group = order[start:start + grad_accum]
            optimizer.zero_grad(set_to_none=True)
            accumulated = 0.0
            for micro_start in range(0, len(group), micro_batch):
                indices = group[micro_start:micro_start + micro_batch]
                loss = loss_batch(indices) if len(indices) > 1 else loss_at(indices[0])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"记录 {indices} 产生非有限损失。")
                weight = len(indices) / len(group)
                (loss * weight).backward()
                accumulated += float(loss.detach()) * weight
            norm = torch.nn.utils.clip_grad_norm_(trainables, max_grad_norm, error_if_nonfinite=True)
            step = len(history) + 1
            learning_rate = step_learning_rate(args, step, schedule_steps)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate
            optimizer.step()
            history.append({"step": step, "epoch": epoch + 1, "loss": accumulated,
                            "grad_norm": float(norm), "samples": len(group), "lr": learning_rate})
            if step == first_step or step % 10 == 0:
                recent = history[-20:]
                mean_loss = sum(entry["loss"] for entry in recent) / len(recent)
                print(f"epoch={epoch + 1}/{args.epochs} step={step}/{total_steps} loss={accumulated:.5f} "
                      f"loss_avg20={mean_loss:.5f} lr={learning_rate:.3g} "
                      f"records={len(group)} microbatch={micro_batch} accumulation={ceil(len(group) / micro_batch)}",
                      flush=True)
            next_record = start + len(group)
            epoch_done = next_record == len(order)
            next_epoch = epoch + int(epoch_done)
            stop = next_epoch == args.epochs or (args.max_steps and step >= args.max_steps)
            save_epoch = epoch_done and args.save_every_epochs and next_epoch % args.save_every_epochs == 0
            save_step = args.save_every_steps and step % args.save_every_steps == 0
            if stop or save_epoch or save_step:
                progress = {"run": run, "step": step, "next_epoch": next_epoch,
                            "next_record": 0 if epoch_done else next_record}
                path = publish(args.out, progress, parameters, optimizer, history, export)
                print(f"已保存检查点 → {path}", flush=True)
            if stop:
                return history
    return history


def _projection(args, cfg, rows, run, checkpoint):
    embedding_id = embedding_model_id(cfg, args.embedding_adapter)
    with loaded(lambda: Embedder(cfg, args.embedding_adapter)) as encoder:
        _, vectors = encoder.encode(_triplet_views(rows))
    source = torch.from_numpy(vectors.reshape(len(rows), 3, -1))
    dimension = source.shape[-1]
    rank = min(args.rank, dimension)
    # 零输出初始化使优化开始时的检索行为与冻结模型一致。
    down = torch.nn.Parameter(torch.randn(dimension, rank) * args.projection_init_std)
    up = torch.nn.Parameter(torch.zeros(rank, dimension))

    def loss(index):
        batch = source[index:index + 1]
        residual = (batch @ down) @ up
        return (_contrastive(batch + residual, args.contrastive_temperature)
                + args.projection_regularization * residual.square().mean())

    def export(directory):
        delta = (down @ up).detach().numpy()
        save_npz(directory / "projection.npz", delta=delta, embedding_id=embedding_id)

    history = _loop(args, rows, {"down": down, "up": up}, loss, export, run, checkpoint)
    export(args.out)
    return history, {"dimension": dimension, "rank": rank, "embedding_id": embedding_id}


def _setup_lora(model, rank, embedding: bool, *, alpha_multiplier: int = 2, dropout: float = 0.05):
    peft = peft_module()
    layers = {"q_proj", "k_proj", "v_proj", "o_proj"}
    if embedding:
        layers |= {"up_proj", "down_proj", "gate_proj"}
    targets = [name for name, _ in model.named_modules()
               if ".language_model." in "." + name and name.rsplit(".", 1)[-1] in layers]
    if not targets:
        raise ValueError("当前权重结构中没有找到预期的语言层目标，避免误训视觉层。")
    # 不支持把量化参数在训练过程中跨 CPU/磁盘卸载。
    devices = getattr(model, "hf_device_map", {})
    if any(str(device) in {"cpu", "disk"} for device in devices.values()):
        raise RuntimeError("量化模型出现 CPU/磁盘卸载。请减少显存占用或换训练设备。")
    checkpointing = {"use_reentrant": False}
    model.config.use_cache = False
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        model = peft.prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=checkpointing)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=checkpointing)
    config = peft.LoraConfig(r=rank, lora_alpha=alpha_multiplier * rank, target_modules=targets,
                             lora_dropout=dropout, bias="none",
                             task_type=None if embedding else peft.TaskType.CAUSAL_LM)
    tuned = peft.get_peft_model(model, config)
    tuned.train()
    # 只允许 LoRA 参数获得梯度，启动时保存实际注入层以供复现。
    names = [name for name, parameter in tuned.named_parameters() if parameter.requires_grad]
    if not names or any("lora_" not in name or ".language_model." not in name for name in names):
        raise RuntimeError("检测到非预期的可训练参数。")
    return tuned, {"targets": targets, "trainable_parameters": names,
                   "parameter_count": sum(p.numel() for p in tuned.parameters() if p.requires_grad)}


def _embedding_lora(args, cfg, rows, run, checkpoint):
    # 提前导入 PEFT，缺少依赖时无需先将模型载入显存。
    peft_module()
    core = qwen_core()
    encoder = core.load_embedder(cfg.paths["embedding"], int8=cfg.models["embedding_8bit"],
                                 bf16=cfg.models.get("embedding_bf16", False))
    encoder.model, metadata = _setup_lora(encoder.model, args.rank, embedding=True,
                                          alpha_multiplier=args.lora_alpha_multiplier, dropout=args.lora_dropout)
    views = _triplet_views(rows)

    def loss_batch(indices):
        group = [view for index in indices for view in views[3 * index:3 * index + 3]]
        conversations = [encoder.format_model_input(
            text=row.get("text"),
            image=image_with_limit(row["image"], cfg.models["image_side"]) if "image" in row else None,
            instruction=RETRIEVAL_INSTRUCTION,
        ) for row in group]
        batch = {key: tensor.to(encoder.model.device)
                 for key, tensor in encoder._preprocess_inputs(conversations).items()}
        # 官方推理 forward 带 no_grad，训练直接调用底层可微模型及同一个池化函数。
        output = encoder.model(**batch, use_cache=False)
        vectors = encoder._pooling_last(output.last_hidden_state, batch["attention_mask"])
        triplets = vectors.reshape(len(indices), 3, -1)
        return _contrastive(triplets, args.contrastive_temperature)

    def loss(index):
        return loss_batch([index])

    history = _train_lora(args, rows, encoder.model, loss, run, checkpoint, loss_batch=loss_batch)
    return history, metadata


def _sft_example(row, cfg, cards, policy):
    path = Path(row["image"])
    image = open_rgb(path)
    target = parse_object(json.dumps(row["answer"], ensure_ascii=False))
    if row["task"] == "classify":
        if set(target) != {"vortex"} or type(target["vortex"]) is not bool or row.get("reference_ids"):
            raise ValueError("整图分类监督只接受直接观测标签和 vortex 布尔值。")
        return classify_request(image), json.dumps(target, separators=(",", ":"))
    box = pixel_box(row["box"], image.size)
    if box is None or tuple(row["box"]) != box:
        raise ValueError("SFT 记录框不在原图内。")
    tight = image.crop(box)
    refs = []
    if row.get("reference_ids"):
        if not policy:
            raise ValueError("带参考卡的 SFT 需要 prepare-training 导出的 data_policy.json。")
        allowed = frozenset(policy["allowed_train_dates"])
        exclusion = Exclusions(row["date"], row["event_id"], row["sha256"], allowed_dates=allowed)
        refs = [cards[key] for key in row["reference_ids"]
                if not exclusion.reason(cards[key], policy["event_by_date"])]
    if row["task"] == "localize":
        request = locate_request(tight, image if tight.size != image.size else None, refs,
                                 phrase_required="detector_phrase" in target,
                                 protocol=cfg.inference.get("location_protocol", "legacy"))
    elif row["task"] == "verify":
        request = verify_request(tight, image.crop(wider(box, image.size, cfg.inference["context_padding"])),
                                 refs)
        target["card_ids"] = [key for key in target["card_ids"] if key in request.allowed_ids]
    elif row["task"] == "explain_evidence":
        request = evidence_review_request(image, tight,
                                          image.crop(wider(box, image.size, cfg.inference["context_padding"])),
                                          row["candidate_description"])
    else:
        raise ValueError(f"未知 SFT 任务 {row['task']}")
    return request, json.dumps(target, ensure_ascii=False, separators=(",", ":"))


def _assistant_suffix_loss(model, batch, boundary):
    """只计算首个监督 token 的前一位置及之后的词表投影，保留同一因果损失。"""
    start = boundary - 1
    labels = batch["input_ids"][:, start:].clone()
    labels[:, 0] = -100
    labels.masked_fill_(batch["attention_mask"][:, start:] == 0, -100)
    return model(**batch, labels=labels, logits_to_keep=labels.shape[1], use_cache=False).loss


def _instruct_batch_loss(model, prepared, pad_token):
    """对齐回复，保持视觉块顺序并按记录等权计算助手损失。"""
    if len(prepared) == 1:
        sample, boundary = prepared[0]
        return _assistant_suffix_loss(model, {key: value.to(model.device) for key, value in sample.items()}, boundary)
    widths = [sample["input_ids"].shape[1] for sample, _ in prepared]
    sequence = max(widths)
    text = {name: torch.cat([F.pad(sample[name], (sequence - width, 0),
                                 value=pad_token if name == "input_ids" else 0)
                            for (sample, _), width in zip(prepared, widths, strict=True)])
            for name in ("input_ids", "attention_mask")}
    vision = {key: torch.cat([sample[key] for sample, _ in prepared]) for key in ("pixel_values", "image_grid_thw")}
    if any(set(sample) != text.keys() | vision.keys() for sample, _ in prepared):
        raise ValueError("处理器返回了尚未核对批量拼接规则的字段。")
    batch = {key: value.to(model.device) for key, value in {**text, **vision}.items()}
    lengths = [width - boundary for (_, boundary), width in zip(prepared, widths, strict=True)]
    answer_len = torch.tensor(lengths, device=model.device)
    width = max(lengths)
    valid = torch.arange(width, device=model.device)[None, :] >= width - answer_len[:, None]
    targets = batch["input_ids"][:, -width:].masked_fill(~valid, -100)
    logits = model(**batch, logits_to_keep=width + 1, use_cache=False).logits[:, :-1].contiguous()
    losses = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="none")
    return (losses.reshape(len(prepared), width).sum(dim=1) / answer_len).mean()


def _instruct_lora(args, cfg, rows, run, checkpoint):
    peft_module()
    policy_path = args.dataset.parent / "data_policy.json"
    policy = json_read(policy_path) if policy_path.is_file() else None
    cards = read_cards(cfg.paths["image_cards"], cfg.paths["text_cards"]) if (
        any(row.get("reference_ids") for row in rows)) else {}
    model, processor, quant = qwen_core().load_instruct(
        cfg.paths["instruct"], four_bit=cfg.models["instruct_4bit"],
        bf16=cfg.models.get("instruct_bf16", False))
    model, metadata = _setup_lora(model, args.rank, embedding=False,
                                  alpha_multiplier=args.lora_alpha_multiplier, dropout=args.lora_dropout)
    for task, count in Counter(row["task"] for row in rows).items():
        print(f"{task}: {count}", flush=True)

    @lru_cache(maxsize=160)
    def prepared(index):
        request, target = _sft_example(rows[index], cfg, cards, policy)
        return render_request(processor, request, cfg, target)

    def loss(index):
        return loss_batch([index])

    def loss_batch(indices):
        return _instruct_batch_loss(model, [prepared(index) for index in indices], processor.tokenizer.pad_token_id)

    history = _train_lora(args, rows, model, loss, run, checkpoint, loss_batch=loss_batch)
    return history, {**metadata, "base_quantization": quant, "logits_projection": "assistant_suffix"}


def _train_lora(args, rows, model, loss, run, checkpoint, loss_batch=None):
    parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}

    def export(directory):
        model.save_pretrained(directory / "adapter", safe_serialization=True)

    history = _loop(args, rows, parameters, loss, export, run, checkpoint, loss_batch=loss_batch)
    export(args.out)
    return history


def _training_config_digest(cfg, command):
    if cfg.workflow is None:
        return digest(cfg.file)
    if command == "train-instruct":
        return stable_digest({
            "image_side": cfg.models["image_side"], "reference_side": cfg.models["reference_side"],
            "instruct_4bit": cfg.models["instruct_4bit"], "instruct_bf16": cfg.models.get("instruct_bf16", False),
            "context_padding": cfg.inference["context_padding"],
            "location_protocol": cfg.inference.get("location_protocol", "legacy"),
        })
    return stable_digest({
        "image_side": cfg.models["image_side"], "embedding_8bit": cfg.models["embedding_8bit"],
        "embedding_bf16": cfg.models.get("embedding_bf16", False),
        "encoding_batch_size": cfg.models["embedding_batch_size"] if command == "train-projection" else None,
    })


def _training_run(args, cfg, rows, checkpoint: Checkpoint | None):
    """确认恢复的是同一数据、同一底模与同一优化配置，允许扩充总训练预算。"""
    instruct = args.command == "train-instruct"
    model = cfg.paths["instruct" if instruct else "embedding"]
    image_records = (rows if instruct else
                     (row[key] for row in rows for key in ("query", "positive", "negative")))
    inputs = {Path(record["image"]).resolve() for record in image_records if "image" in record}
    if instruct and any(row.get("reference_ids") for row in rows):
        cards = read_cards(cfg.paths["image_cards"], cfg.paths["text_cards"])
        for key in {key for row in rows for key in row.get("reference_ids", [])}:
            card = cards[key]
            if card.tight:
                inputs.update((card.tight, card.context))
        inputs.update((args.dataset.parent / "data_policy.json", cfg.paths["image_cards"],
                       *cfg.paths["text_cards"]))
    run = {
        "command": args.command, "dataset": str(args.dataset.resolve()), "dataset_sha256": digest(args.dataset),
        "config": str(cfg.file), "config_sha256": digest(cfg.file), "records": len(rows),
        "training_config_sha256": _training_config_digest(cfg, args.command),
        "input_files_sha256": stable_digest([(str(path), digest(path)) for path in sorted(inputs)]),
        "base_model_id": stable_digest(model_stamp(model)),
        "embedding_adapter": str(args.embedding_adapter) if args.embedding_adapter else None,
        "embedding_adapter_id": stable_digest(model_stamp(args.embedding_adapter))
        if args.embedding_adapter else None,
        "rank": args.rank, "lr": args.lr, "seed": args.seed, "grad_accum": args.grad_accum,
        "micro_batch_size": args.micro_batch_size,
        "epochs": args.epochs, "max_steps": args.max_steps,
        "lr_schedule_steps": args.epochs * ceil(len(rows) / args.grad_accum),
        "save_every_epochs": args.save_every_epochs, "save_every_steps": args.save_every_steps,
        "resume_from": str(checkpoint.directory) if checkpoint else None,
        **{key: getattr(args, key) for key in OPTIMIZER_DEFAULTS},
    }
    if not checkpoint:
        return run
    immutable = ("command", "dataset_sha256", "records", "input_files_sha256",
                 "base_model_id", "embedding_adapter_id", "rank", "lr", "seed", "grad_accum",
                 *OPTIMIZER_DEFAULTS)
    previous = checkpoint.progress["run"]
    # 试跑的步数上限和后续训练预算不改变首次启动时确定的学习率曲线。
    run["lr_schedule_steps"] = previous.get("lr_schedule_steps", run["lr_schedule_steps"])
    differences = [key for key in immutable if previous.get(key, OPTIMIZER_DEFAULTS.get(key)) != run[key]]
    signature = "training_config_sha256" if "training_config_sha256" in previous else "config_sha256"
    if previous[signature] != run[signature]:
        differences.append("config")
    if differences:
        raise ValueError("续训参数或输入与原训练不一致：" + ", ".join(differences))
    progress = checkpoint.progress
    epoch, record, step = progress["next_epoch"], progress["next_record"], progress["step"]
    steps_per_epoch = ceil(len(rows) / args.grad_accum)
    if (epoch < 0 or not 0 <= record < len(rows) or record % args.grad_accum
            or step != epoch * steps_per_epoch + record // args.grad_accum):
        raise ValueError("检查点的轮数、步数与样本位置不一致。")
    if step >= args.epochs * steps_per_epoch or (args.max_steps and step >= args.max_steps):
        raise ValueError("检查点已达到目标训练步数。请增大累计 --epochs 或 --max-steps。")
    return run


def train(args, cfg):
    source = getattr(args, "resume_from", None)
    checkpoint = read_checkpoint(source) if source else None
    training_settings(args, checkpoint)
    rows = list(jsonl_read(args.dataset))
    if not rows or any(row.get("partition") != "train" for row in rows):
        raise ValueError("训练文件须包含由 prepare-training 生成的 train 监督记录。")
    run = _training_run(args, cfg, rows, checkpoint)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    json_dump(args.out / "run.json", run)
    implementation = {"train-projection": _projection, "train-embedding": _embedding_lora,
                      "train-instruct": _instruct_lora}[args.command]
    history, metadata = implementation(args, cfg, rows, run, checkpoint)
    jsonl_dump(args.out / "loss.jsonl", history)
    device_peak = ({"cuda_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                    "cuda_peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3)}
                   if torch.cuda.is_available() else {})
    latest = read_checkpoint(args.out)
    json_dump(args.out / "checkpoint.json", {
        "steps": len(history), "resumed_from_step": checkpoint.progress["step"] if checkpoint else 0,
        "latest": latest.directory.relative_to(args.out.resolve()).as_posix(), **metadata, **device_peak,
    })
    print(f"累计完成 {len(history)} 个优化步 → {args.out}")
