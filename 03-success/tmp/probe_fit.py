"""验证 qwen_core._fit_image：大图先缩，样本图不动。"""
import sys

from PIL import Image
from transformers import AutoProcessor

sys.path.insert(0, r"D:\success\qwen_call_demo_20261119")
import qwen_core

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
processor = AutoProcessor.from_pretrained(r"D:\success\Qwen3-VL-4B", local_files_only=True)


def tokens(image):
    msgs = [{"role": "user", "content": [{"type": "image", "image": image},
                                         {"type": "text", "text": "描述。"}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    out = processor(text=[text], images=[image], return_tensors="pt")
    return int((out["input_ids"] == 151655).sum())


big = Image.new("RGB", (3000, 3000), (20, 20, 30))
print("3000² 原图 token:", tokens(big))
print("3000² 缩放后 token:", tokens(qwen_core._fit_image(big, 768 * 32 * 32)),
      "尺寸", qwen_core._fit_image(big, 768 * 32 * 32).size)

with Image.open(r"D:\success\qwen_call_demo_20261119\samples\sample_N0001.png") as im:
    small = im.convert("RGB")
print("440² 样本 token:", tokens(small), "-> 缩放后", tokens(qwen_core._fit_image(small, 768 * 32 * 32)),
      "尺寸", qwen_core._fit_image(small, 768 * 32 * 32).size)
