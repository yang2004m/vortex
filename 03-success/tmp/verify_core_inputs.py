"""按 qwen_core.answer_image 改动后的同一路径构造输入（只用 processor，不加载模型）。"""
import sys

from PIL import Image
from transformers import AutoProcessor

sys.path.insert(0, r"D:\success\qwen_call_demo_20261119")
import qwen_core

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
processor = AutoProcessor.from_pretrained(r"D:\success\Qwen3-VL-4B", local_files_only=True)

path = r"D:\success\qwen_call_demo_20261119\samples\sample_N0001.png"
with Image.open(path) as im:
    image = im.convert("RGB")
image = qwen_core._fit_image(image, 768 * 32 * 32)

messages = [{"role": "user", "content": [
    {"type": "image", "image": path}, {"type": "text", "text": "描述这张图。"}]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
print("size", image.size, "image_tokens", int((inputs["input_ids"] == 151655).sum()),
      "total", inputs["input_ids"].shape[1])
print("tail", repr(text[-40:]))
