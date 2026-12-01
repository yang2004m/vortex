"""比较两条路径：直接喂 PIL vs 走 qwen_vl_utils.process_vision_info（后者才认 max_pixels）。"""
import sys

from PIL import Image
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MODEL = r"D:\success\Qwen3-VL-4B"
IMAGE = r"D:\success\qwen_call_demo_20261119\samples\sample_N0001.png"
IMAGE_TOKEN_ID = 151655

processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
with Image.open(IMAGE) as im:
    image = im.convert("RGB")

def build(mp):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": IMAGE, "max_pixels": mp},
        {"type": "text", "text": "描述这张图。"},
    ]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), messages

for label, mp in [("默认", 768 * 32 * 32), ("128x32x32", 128 * 32 * 32)]:
    text, messages = build(mp)

    a = processor(text=[text], images=[image], return_tensors="pt")
    na = int((a["input_ids"] == IMAGE_TOKEN_ID).sum())

    imgs, vids, vkw = process_vision_info(messages, image_patch_size=16,
                                          return_video_metadata=True, return_video_kwargs=True)
    b = processor(text=[text], images=imgs, return_tensors="pt")
    nb = int((b["input_ids"] == IMAGE_TOKEN_ID).sum())
    print(f"{label:<12} 直接给PIL={na:4d}  process_vision_info={nb:4d}  "
          f"处理后尺寸={imgs[0].size if imgs else None}")
