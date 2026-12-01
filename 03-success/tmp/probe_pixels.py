"""只跑 processor（不加载模型），看不同 max_pixels 下图像占多少 token。"""
import sys

import transformers
from PIL import Image
from transformers import AutoProcessor

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MODEL = r"D:\success\Qwen3-VL-4B"
IMAGE = r"D:\success\qwen_call_demo_20261119\samples\sample_N0001.png"
IMAGE_TOKEN_ID = 151655

processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
with Image.open(IMAGE) as im:
    image = im.convert("RGB")
print("原图尺寸", image.size)

for label, mp in [("768x32x32", 768 * 32 * 32), ("256x32x32", 256 * 32 * 32),
                  ("128x32x32", 128 * 32 * 32), ("64x32x32", 64 * 32 * 32)]:
    messages = [{"role": "user", "content": [
        {"type": "image", "image": IMAGE, "max_pixels": mp},
        {"type": "text", "text": "描述这张图。"},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    n = int((inputs["input_ids"] == IMAGE_TOKEN_ID).sum())
    print(f"max_pixels={label:<10} 图像 token={n:4d}  总 token={inputs['input_ids'].shape[1]}")

print("transformers", transformers.__version__)
