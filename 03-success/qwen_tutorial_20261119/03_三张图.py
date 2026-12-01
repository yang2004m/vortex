"""03 一次输入三张图：让模型看图、比较、归纳。

怎么运行（二选一）：
  1) 双击同目录的「运行-03.bat」
  2) PowerShell:
     cd D:\success
     .venv\Scripts\python.exe qwen_tutorial_20261119\03_三张图.py

和 01 的差别只有两处：
  1. content 里放三个 {"type": "image"}，顺序就是"第一张、第二张、第三张"；
  2. processor(images=[...]) 要按同样的顺序传三张 PIL 图。
"""

import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

MODEL_DIR = r"D:\success\Qwen3-VL-4B"

# 三张图，按你要提问的顺序排。可以换成任意三张，甚至尺寸不同也没关系。
IMAGES = [
    r"D:\success\qwen_tutorial_20261119\samples\p1.png",
    r"D:\success\qwen_tutorial_20261119\samples\p2.png",
    r"D:\success\qwen_tutorial_20261119\samples\p3.png",
]

# 提示词里用"第一张/第二张/第三张"跟 IMAGES 的顺序对应。
PROMPT = (
    "下面按顺序给你三张全天空极光相机的灰度图像：第一张、第二张、第三张。"
    "请先用一句话分别描述每张图里最亮的极光结构（位置和走向），"
    "再指出三张图最主要的差别。用中文回答。"
)

MAX_NEW_TOKENS = 400

for p in IMAGES:
    if not Path(p).exists():
        raise SystemExit(f"找不到图片：{p}")

free, total = torch.cuda.mem_get_info()
print(f"[0] 显存：空闲 {free / 1024 ** 3:.1f} GiB / 共 {total / 1024 ** 3:.1f} GiB")
if free < 3.2 * 1024 ** 3:
    raise SystemExit(
        "    显存不够。三张图本身只多占几十 MB，但模型要 2.8 GiB 左右。\n"
        "    请先关掉占显卡的程序（尤其是之前开着的「看图回答」窗口）。"
    )

print("[1] 正在加载模型 …", flush=True)
processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_DIR, quantization_config=bnb, device_map="auto",
    dtype=torch.float16, attn_implementation="sdpa", local_files_only=True).eval()


# ============================================================================
# 把三张图读进内存。每张都先缩到长边 768，避免大图把 token 数撑爆。
# ============================================================================
pil_images = []
for p in IMAGES:
    with Image.open(p) as im:
        img = im.convert("RGB")
    img.thumbnail((768, 768))
    pil_images.append(img)
    print(f"    {Path(p).name}: {img.size[0]}x{img.size[1]}")

# ============================================================================
# 关键：content 列表里放三个 image 条目 + 一段文字。
# 顺序 = 模型理解的"第一张、第二张、第三张"，必须和 pil_images 一致。
# 只放 2 个 image 却传 3 张图，或者反过来，都会直接报错。
# ============================================================================
content = [{"type": "image", "image": p} for p in IMAGES]
content.append({"type": "text", "text": PROMPT})
messages = [{"role": "user", "content": content}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print("\n[2] 模板里出现了 "
      f"{text.count('<|vision_start|>')} 段图片占位符（应该是 3 段）")

inputs = processor(text=[text], images=pil_images, return_tensors="pt", padding=True)
inputs = inputs.to(model.device)

n_image_tokens = int((inputs["input_ids"] == model.config.image_token_id).sum())
print(f"    输入总长 {inputs['input_ids'].shape[1]} token，"
      f"其中图像 {n_image_tokens} 个（三张图加起来）")

# ============================================================================
# 生成。和 01 完全一样：三张图在模型看来就是"一段更长的输入"，
# 不是三次调用，所以只花一次前向的时间。
# ============================================================================
t0 = time.perf_counter()
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                            temperature=None, top_k=None, top_p=None)
seconds = time.perf_counter() - t0

new_tokens = output[:, inputs["input_ids"].shape[1]:]
answer = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

eos = model.generation_config.eos_token_id
eos_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos}
truncated = int(output[0, -1]) not in eos_ids

print(f"[3] 生成 {new_tokens.shape[1]} token，用时 {seconds:.1f} 秒，"
      f"{'被截断' if truncated else '自然收尾'}")
print("-" * 70)
print(answer)
print("-" * 70)
print(f"[4] 显存峰值 {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GiB")
