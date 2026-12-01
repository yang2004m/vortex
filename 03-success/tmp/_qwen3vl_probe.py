"""Qualitative Qwen3-VL-4B-Instruct probe on one all-sky auroral frame.

Four passes, same image, to see what the Instruct model says about
(a) the whole frame and (b) a 4x4 tiling, under the user's exact prompt
and under a corrected prompt ("aurora" instead of "laser").
"""
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL = r"D:/success/Qwen3-VL-4B"
IMG = Path(r"D:/success/data/杨卓强审核/image/train/002/c_N20031219G033143.jpg")
OUT = Path(r"D:/success/tmp/qwen3vl_instruct_output.txt")

PROMPT_USER = "这是一张激光图，请详细解说一下这张的形状特点"
PROMPT_FIXED = "这是一张极光全天空相机图像，请详细解说一下这张图的形状特点"
TILE_PROMPT = ("这是一张极光全天空相机图像，已按 4x4 切成 16 块，"
               "按行优先顺序给出（第1块为左上角，第16块为右下角）。"
               "请详细解说每一块里出现的形状特点，并指出哪一块含有弯曲回折的结构。")


def log(s):
    print(s, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def build_model():
    from transformers import BitsAndBytesConfig
    try:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        m = AutoModelForImageTextToText.from_pretrained(
            MODEL, quantization_config=bnb, device_map="auto",
            dtype=torch.float16, attn_implementation="sdpa")
        log("[load] 4-bit nf4 on GPU")
        return m
    except Exception as e:
        log(f"[load] 4-bit failed ({type(e).__name__}: {e}); falling back to fp16 + device_map auto")
        m = AutoModelForImageTextToText.from_pretrained(
            MODEL, dtype=torch.float16, device_map="auto", attn_implementation="sdpa")
        return m


def make_tiles(im, n=4):
    w, h = im.size
    tiles = []
    for r in range(n):
        for c in range(n):
            box = (c * w // n, r * h // n, (c + 1) * w // n, (r + 1) * h // n)
            tiles.append(im.crop(box))
    return tiles


def ask(model, processor, images, prompt, tag):
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)
    inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    n_img_tok = int((inputs["input_ids"] == model.config.image_token_id).sum()) \
        if hasattr(model.config, "image_token_id") else -1
    log(f"\n{'='*78}\n[{tag}]  images={len(images)}  image_tokens={n_img_tok}  "
        f"seq_len={inputs['input_ids'].shape[1]}\n prompt={prompt}\n{'='*78}")
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=700, do_sample=False,
                             repetition_penalty=1.05)
    ans = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)[0].strip()
    log(f"(generated in {time.time()-t0:.1f}s)\n{ans}")


def main():
    only = __import__("os").environ.get("AE_PASSES", "BCD")
    if "A" in only:
        OUT.write_text("", encoding="utf-8")
    im = Image.open(IMG).convert("RGB")
    log(f"\n### rerun passes: {only}")
    tiles = make_tiles(im, 4)

    processor = AutoProcessor.from_pretrained(MODEL)
    model = build_model()
    model.eval()

    if "A" in only:
        ask(model, processor, [im], PROMPT_USER, "A. 整图 + 原提示词(激光)")
    if "B" in only:
        ask(model, processor, [im], PROMPT_FIXED, "B. 整图 + 改正提示词(极光)")
    if "C" in only:
        ask(model, processor, tiles, TILE_PROMPT, "C. 16 块切片")
    if "D" in only:
        ask(model, processor, [im] + tiles, TILE_PROMPT, "D. 整图 + 16 块切片")
    log("\n[done]")


if __name__ == "__main__":
    main()
