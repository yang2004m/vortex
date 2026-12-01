"""单条样本调用本地 Qwen3-VL-4B-Instruct：图像 + 提示词 -> 文本回答。

用法（在 D:\\success 下）：
    .venv\\Scripts\\python.exe qwen_call_demo_20261119\\instruct_demo.py ^
        --image "data\\真实图片与人工框_150张_20261111\\images\\new50_positive_N0001.jpg" ^
        --prompt "用中文描述这张全天空极光图像中的亮结构。"

要点：
  1. 图像和文本都放进同一条 user message，靠 chat template 生成
     <|vision_start|><|image_pad|><|vision_end|> 占位符；
  2. processor(text=..., images=...) 把图切成 patch 并替换占位符；
  3. 6 GB 显存的 RTX 2060 必须用 NF4 4-bit（BF16 权重约 9 GB，装不下）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "Qwen3-VL-4B"
DEFAULT_PROMPT = "用中文描述这张全天空极光图像：最亮的结构在画面什么位置、走向如何、有没有回折或近闭合。"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen3-VL-4B-Instruct 单图单问 demo")
    p.add_argument("--image", required=True, help="图像路径")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="提示词")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="模型目录")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-pixels", type=int, default=768 * 32 * 32,
                   help="单图像素上限；越大越清晰也越吃显存")
    p.add_argument("--no-4bit", action="store_true", help="关闭 NF4，用 fp16（需要 >10 GB 显存）")
    p.add_argument("--json-out", default="", help="把结果写到指定 json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image).resolve()
    if not image_path.exists():
        raise SystemExit(f"找不到图像: {image_path}")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用；本 demo 需要 GPU")

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)

    if args.no_4bit:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=torch.float16, device_map="auto",
            attn_implementation="sdpa", local_files_only=True,
        ).eval()
        quant = "fp16"
    else:
        quant = "NF4 4-bit"
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, quantization_config=bnb, device_map="auto",
            dtype=torch.float16, attn_implementation="sdpa", local_files_only=True,
        ).eval()
    load_s = time.perf_counter() - t0

    with Image.open(image_path) as im:
        image = im.convert("RGB")
        size = image.size

    # 1) 图像与提示词放进同一条消息；这里只给图像路径，processor 负责读像素
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": str(image_path), "max_pixels": args.max_pixels},
            {"type": "text", "text": args.prompt},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    inputs = inputs.to(model.device)
    n_image_tokens = int((inputs["input_ids"] == model.config.image_token_id).sum())

    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
            temperature=None, top_k=None, top_p=None,
        )
    gen_s = time.perf_counter() - t1
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    answer = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
    n_new = int(new_tokens.shape[1])
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3

    print("=" * 72)
    print(f"image      : {image_path}  {size[0]}x{size[1]}")
    print(f"model      : {Path(args.model).name}  [{quant}]")
    print(f"image tok  : {n_image_tokens}   prompt tok: {inputs['input_ids'].shape[1]}")
    print(f"load       : {load_s:.1f}s   generate: {gen_s:.2f}s  "
          f"({n_new / max(gen_s, 1e-6):.1f} tok/s)   peak VRAM: {peak:.2f} GiB")
    print("-" * 72)
    print(f"prompt> {args.prompt}")
    print(f"answer> {answer}")
    print("=" * 72)

    if not answer:
        raise SystemExit("模型返回空字符串")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "model": Path(args.model).name, "quantization": quant,
            "image": str(image_path), "image_size": list(size),
            "prompt": args.prompt, "answer": answer,
            "image_tokens": n_image_tokens, "new_tokens": n_new,
            "load_seconds": round(load_s, 2), "generate_seconds": round(gen_s, 2),
            "peak_vram_gib": round(peak, 3),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.json_out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
