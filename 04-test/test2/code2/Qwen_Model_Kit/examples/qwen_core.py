"""两个模型的最薄封装：加载 + 单次推理。GUI 和命令行 demo 都调用这里。

不要在主线程里调用 `load_*`，它会阻塞十几秒；GUI 里放在后台线程。
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
INSTRUCT_DIR = ROOT / "models" / "Qwen3-VL-4B"
EMBEDDING_DIR = ROOT / "models" / "Qwen3-VL-Embedding-2B"
INSTRUCTION = "Represent the user's input."


# --------------------------------------------------------------------------
# Instruct：图像 + 提示词 -> 文本
# --------------------------------------------------------------------------
def load_instruct(model_dir: Path = INSTRUCT_DIR, four_bit: bool = True, bf16: bool = False):
    """加载 Qwen3-VL-4B-Instruct。6 GB 显存必须 four_bit=True。"""
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    dtype = torch.bfloat16 if bf16 else torch.float16
    if four_bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            str(model_dir), quantization_config=bnb, device_map="auto",
            dtype=dtype, attn_implementation="sdpa", local_files_only=True,
        ).eval()
        quant = "NF4 4-bit (BF16 compute)" if bf16 else "NF4 4-bit"
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            str(model_dir), dtype=dtype, device_map="auto",
            attn_implementation="sdpa", local_files_only=True,
        ).eval()
        quant = "bf16" if bf16 else "fp16"
    return model, processor, quant


def _fit_image(image: Image.Image, max_pixels: int) -> Image.Image:
    """把长边压到 sqrt(max_pixels) 以内再喂给 processor。

    Qwen3-VL 的 processor 默认**不设**像素上限：3000x3000 的原图会变成 8836 个
    图像 token，又慢又吃显存。自己先缩，行为才可控（440x440 的图不会被改动）。
    """
    max_side = int(max_pixels ** 0.5)
    if max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), Image.LANCZOS)
    return image


def answer_image(model, processor, image_path, prompt: str,
                 max_new_tokens: int = 512, max_pixels: int = 768 * 32 * 32) -> dict:
    """一张图 + 一句问题 -> 模型回答。返回 answer/耗时/token 数/显存峰值。"""
    image_path = Path(image_path)
    with Image.open(image_path) as im:
        image = im.convert("RGB")
        size = image.size
    image = _fit_image(image, max_pixels)

    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(image_path)},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    inputs = inputs.to(model.device)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_k=None, top_p=None,
        )
    seconds = time.perf_counter() - t0

    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    answer = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

    # 最后一个是 EOS 才算自然结束；否则就是撞上了 max_new_tokens 被截断
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos}
    last_id = int(output[0, -1])
    truncated = last_id not in eos_ids

    return {
        "answer": answer,
        "image": str(image_path),
        "image_size": list(size),
        "prompt": prompt,
        "new_tokens": int(new_tokens.shape[1]),
        "truncated": truncated,
        "last_token_id": last_id,
        "seconds": round(seconds, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
        if torch.cuda.is_available() else None,
    }


def continue_answer(model, processor, image_path, prompt: str, partial: str,
                    max_new_tokens: int = 256,
                    max_pixels: int = 768 * 32 * 32) -> dict:
    """把已写出的半截回答作为 assistant 前缀，让模型接着往下写。"""
    image_path = Path(image_path)
    with Image.open(image_path) as im:
        image = im.convert("RGB")
    image = _fit_image(image, max_pixels)

    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(image_path)},
        {"type": "text", "text": prompt},
    ]}]
    # 只渲染到 "<|im_start|>assistant\n"，再把半截回答直接接在后面。
    # 不能用带 assistant 消息的 apply_chat_template：模板会给它补上 <|im_end|>，
    # 模型以为这一轮已经结束，只会吐换行。
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = text + partial
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    inputs = inputs.to(model.device)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_k=None, top_p=None,
        )
    seconds = time.perf_counter() - t0

    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    extra = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos}
    truncated = int(output[0, -1]) not in eos_ids
    return {
        "text": extra,
        "new_tokens": int(new_tokens.shape[1]),
        "truncated": truncated,
        "seconds": round(seconds, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
        if torch.cuda.is_available() else None,
    }


# --------------------------------------------------------------------------
# Embedding：图像 / 文本 -> 2048 维向量
# --------------------------------------------------------------------------
def _load_official_script(model_dir: Path):
    script = Path(model_dir) / "scripts" / "qwen3_vl_embedding.py"
    if not script.exists():
        raise FileNotFoundError(f"缺少官方脚本: {script}")
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding_official", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_embedder(model_dir: Path = EMBEDDING_DIR, int8: bool = True,
                  max_pixels: int = 1024 * 32 * 32, bf16: bool = False):
    """加载 Qwen3-VL-Embedding-2B，返回官方 Qwen3VLEmbedder 实例。

    官方 __init__ 结尾固定调用 .to(device)，而 bitsandbytes 8-bit 模型不允许 .to()，
    所以这里按官方实现等价地组装对象，其余方法全部复用官方代码。
    """
    official = _load_official_script(Path(model_dir))

    emb = official.Qwen3VLEmbedder.__new__(official.Qwen3VLEmbedder)
    emb.max_length = 8192
    emb.min_pixels = 4 * 32 * 32
    emb.max_pixels = max_pixels
    emb.total_pixels = 10 * 768 * 32 * 32
    emb.fps = 1
    emb.num_frames = 64
    emb.max_frames = 64
    emb.default_instruction = INSTRUCTION

    if int8:
        emb.model = official.Qwen3VLForEmbedding.from_pretrained(
            str(model_dir), trust_remote_code=True,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map="cuda", attn_implementation="sdpa",
        ).eval()
    else:
        emb.model = official.Qwen3VLForEmbedding.from_pretrained(
            str(model_dir), trust_remote_code=True, dtype=torch.bfloat16 if bf16 else torch.float16,
            attn_implementation="sdpa",
        ).to("cuda").eval()
    emb.processor = official.Qwen3VLProcessor.from_pretrained(
        str(model_dir), padding_side="right",
    )
    return emb


def rank_captions(emb, image_path, captions: list[str]) -> list[dict]:
    """图像与多条候选描述的余弦相似度，从高到低排序。"""
    with Image.open(image_path) as im:
        image = im.convert("RGB")

    e_img = emb.process([{"image": image, "instruction": INSTRUCTION}], normalize=True)
    e_txt = emb.process([{"text": t, "instruction": INSTRUCTION} for t in captions],
                        normalize=True)
    cos = (e_img.float().cpu().numpy() @ e_txt.float().cpu().numpy().T)[0]
    order = np.argsort(-cos)
    return [{"caption": captions[i], "score": round(float(cos[i]), 4)} for i in order]


def peak_vram_gib() -> float | None:
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
