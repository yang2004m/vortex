"""CPU 兜底验证：显存被占满时，用同一套逻辑在 CPU 上跑通（慢，只验证代码）。"""
import sys
import time

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MODEL = r"D:\success\Qwen3-VL-4B"
IMAGE = r"D:\success\qwen_call_demo_20261119\samples\sample_N0001.png"
PROMPT = ("这是一张全天空极光相机（ASI）拍摄的灰度图像：鱼眼镜头对准天顶，"
          "外围八边形是相机外壳遮挡，暗背景是夜空，图中的亮带是极光。"
          "请用中文描述最亮结构的位置和走向。")

t0 = time.perf_counter()
processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
messages = [{"role": "user", "content": [
    {"type": "image", "image": IMAGE, "max_pixels": 256 * 32 * 32},
    {"type": "text", "text": PROMPT},
]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print("template tail:", text[-90:].replace("\n", "\\n"), flush=True)

with Image.open(IMAGE) as im:
    image = im.convert("RGB")
inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
print("input tokens:", inputs["input_ids"].shape[1], flush=True)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL, dtype=torch.float32, device_map="cpu", local_files_only=True).eval()
print(f"cpu load {time.perf_counter() - t0:.1f}s", flush=True)

n_img = int((inputs["input_ids"] == model.config.image_token_id).sum())
print("image tokens:", n_img, flush=True)

t1 = time.perf_counter()
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=12, do_sample=False)
new = output[:, inputs["input_ids"].shape[1]:]
print(f"gen {time.perf_counter() - t1:.1f}s, new={new.shape[1]}", flush=True)
print(processor.batch_decode(new, skip_special_tokens=True)[0].strip(), flush=True)
eos = model.generation_config.eos_token_id
eos_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos}
print("truncated:", int(output[0, -1]) not in eos_ids, flush=True)
