"""只用 processor 验证三图输入：占位符数量、图像 token 数。"""
import sys

from PIL import Image
from transformers import AutoProcessor

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
processor = AutoProcessor.from_pretrained(r"D:\success\Qwen3-VL-4B", local_files_only=True)
IMAGES = [rf"D:\success\qwen_tutorial_20261119\samples\p{i}.png" for i in (1, 2, 3)]

pil = []
for p in IMAGES:
    with Image.open(p) as im:
        img = im.convert("RGB")
    img.thumbnail((768, 768))
    pil.append(img)

content = [{"type": "image", "image": p} for p in IMAGES]
content.append({"type": "text", "text": "比较这三张图。"})
messages = [{"role": "user", "content": content}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=pil, return_tensors="pt", padding=True)
print("vision blocks:", text.count("<|vision_start|>"))
print("image tokens:", int((inputs["input_ids"] == 151655).sum()),
      "total:", inputs["input_ids"].shape[1])
print("sizes:", [im.size for im in pil])
print("tail:", repr(text[-30:]))
