"""Ask Qwen3-VL-4B to describe 5 vortex crops and 5 matched non-vortex crops.

Two passes per crop:
  P1 open description, neutral, morphology only, class not mentioned
  P2 forced binary: does the bright band fold back / knot / loop?

Crops are presented one at a time so the answers are independent.
"""
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig

MODEL = r"D:/success/Qwen3-VL-4B"
CROPS = Path(r"D:/success/tmp/crops_vn2")
OUT = Path(r"D:/success/tmp/qwen_vn_output.txt")
LOG = []

P1 = ("这是从一台全天空极光相机（鱼眼镜头，视场为圆形）拍摄的灰度图像中裁出的一个局部区域。\n"
      "请只描述你在这块区域里实际看到的形状，用 3-4 句话回答：\n"
      "1) 有没有明显的亮带或亮弧；\n"
      "2) 亮带的走向，以及弯曲程度（接近直线 / 缓慢弯曲 / 明显弯曲）；\n"
      "3) 有没有折返、回折、打结、成环，或 S 形 / Z 形转折；\n"
      "4) 区域内部有没有暗区、亮斑或断裂。\n"
      "不要推测这是什么物理现象，不要评价图像质量或拍摄条件。"
      "如果几乎看不到结构，就直接回答“无明显结构”。")

P2 = ("这块区域里，那条亮带本身是否出现了折返、回折、打结、成环，或 S 形 / Z 形转折？\n"
      "只回答“有”或“没有”，不要解释，不要补充其他内容。")


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def load_model():
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    m = AutoModelForImageTextToText.from_pretrained(
        MODEL, quantization_config=bnb, device_map="auto",
        dtype=torch.float16, attn_implementation="sdpa")
    m.eval()
    return m


def ask(model, proc, img, prompt, max_new):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=[img], return_tensors="pt", padding=True)
    inp = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inp.items()}
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False,
                             repetition_penalty=1.05)
    return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def main():
    OUT.write_text("", encoding="utf-8")
    proc = AutoProcessor.from_pretrained(MODEL)
    log("loading model ...")
    t0 = time.time()
    model = load_model()
    log(f"loaded in {time.time()-t0:.0f}s\n")

    for tag in ["V", "N"]:
        for k in range(1, 6):
            p = CROPS / f"{tag}{k}.png"
            img = Image.open(p).convert("RGB")
            log("=" * 78)
            log(f"[{tag}{k}]  source crop {img.size[0]}x{img.size[1]}")
            log("=" * 78)
            t = time.time()
            d = ask(model, proc, img, P1, 320)
            log(f"--- P1 description ({time.time()-t:.0f}s) ---")
            log(d)
            b = ask(model, proc, img, P2, 8)
            log(f"--- P2 fold? -> {b.strip()}")
            log("")
        (OUT).write_text("\n".join(LOG), encoding="utf-8")
    log(f"saved {OUT}")


if __name__ == "__main__":
    main()
