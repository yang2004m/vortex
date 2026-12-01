"""超大图直接喂 processor，看它默认会压到多少 token。"""
import sys

from PIL import Image
from transformers import AutoProcessor

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
processor = AutoProcessor.from_pretrained(r"D:\success\Qwen3-VL-4B", local_files_only=True)
big = Image.new("RGB", (3000, 3000), (20, 20, 30))
print("preprocessor max_pixels:", getattr(processor.image_processor, "max_pixels", None))
messages = [{"role": "user", "content": [
    {"type": "image", "image": big},
    {"type": "text", "text": "描述。"},
]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
out = processor(text=[text], images=[big], return_tensors="pt")
print("3000x3000 -> image tokens:", int((out["input_ids"] == 151655).sum()))
