"""01 看图问答：把一张图和一句话交给 Qwen3-VL-4B，打印回答。

怎么运行（二选一）：
  1) 双击同目录的「运行-01.bat」
  2) 打开 PowerShell，执行：
     cd D:\success
     .venv\Scripts\python.exe qwen_tutorial_20261119\01_看图问答.py

这个文件从上到下分四段，一段一段看：
  第 1 段  加载模型（约 10 秒，只做一次）
  第 2 段  把「图片 + 问题」变成模型能吃的输入
  第 3 段  让模型生成回答
  第 4 段  改参数看看区别
"""

import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

# ============================================================================
# 第 0 段：三个可以随便改的常量
# ============================================================================
MODEL_DIR = r"D:\success\Qwen3-VL-4B"                                  # 模型目录
IMAGE = r"D:\success\qwen_call_demo_20261119\samples\sample_N0001.png"  # 要看的图
PROMPT = (                                                             # 你要问的话
    "这是一张全天空极光相机（ASI）拍摄的灰度图像：鱼眼镜头对准天顶，"
    "外围八边形是相机外壳遮挡，暗背景是夜空，图中的亮带是极光。"
    "请用中文描述：最亮的结构在画面什么位置、主要走向是什么、有没有回折或近闭合。"
)
MAX_NEW_TOKENS = 512   # 最多让模型写多少 token（中文大约 1 token ≈ 1 个字）

if not Path(IMAGE).exists():
    raise SystemExit(f"找不到图片：{IMAGE}\n请把第 0 段的 IMAGE 改成你自己的图片路径。")

# 显存预检：4bit 的 4B 模型大约要 3 GiB。不够就提前说清楚，别等加载到一半才崩。
free, total = torch.cuda.mem_get_info()
print(f"[0] 显存：空闲 {free / 1024 ** 3:.1f} GiB / 共 {total / 1024 ** 3:.1f} GiB")
if free < 3.0 * 1024 ** 3:
    raise SystemExit(
        "    显存不够，模型装不下。\n"
        "    请关掉占显卡的程序（浏览器里的视频/地图页、ChatGPT、QQ 音乐等）后重试。\n"
        "    想看谁在占：在 PowerShell 里执行 nvidia-smi"
    )


# ============================================================================
# 第 1 段：加载模型
#
# 三个东西各管一件事：
#   processor  —— 「翻译官」：把图片缩放、切片，把文字变成编号
#   model      —— 模型本体（30 多亿参数）
#   4bit 量化  —— 6 GB 显存装不下完整模型（约 8.7 GB），压成 4bit 后约 2.2 GB
# ============================================================================
print("[1] 正在加载模型（第一次约 10 秒）…", flush=True)

processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)

bnb = BitsAndBytesConfig(
    load_in_4bit=True,              # 用 4bit 存权重
    bnb_4bit_quant_type="nf4",      # 量化方式，NF4 是论文里效果最好的那种
    bnb_4bit_compute_dtype=torch.float16,   # 计算时用 fp16
    bnb_4bit_use_double_quant=True,         # 再压一次，省一点显存
)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_DIR,
    quantization_config=bnb,
    device_map="auto",              # 自动放到显卡上
    dtype=torch.float16,
    attn_implementation="sdpa",
    local_files_only=True,          # 只用本地文件，不联网
).eval()                            # eval() = 推理模式，关掉训练用的东西

n_params = sum(p.numel() for p in model.parameters()) / 1e9
print(f"    模型 {n_params:.2f}B 参数，已占显存 {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GiB")


# ============================================================================
# 第 2 段：把「图片 + 问题」变成输入
#
# 关键点：图片和文字要放在同一条 user 消息里。
# apply_chat_template 会按模型的对话格式拼文本，并在放图片的地方插入
# <|vision_start|><|image_pad|><|vision_end|> 三个特殊符号。
# processor 再把 <|image_pad|> 换成真正的图像特征。
# ============================================================================
def ask(image_path: str, prompt: str, max_new_tokens: int = 512,
        verbose: bool = False) -> dict:
    with Image.open(image_path) as im:
        image = im.convert("RGB")
    original_size = image.size

    # 图像 token 数 ≈ 像素数 / 1024：440x440 约 196 个，3000x3000 会变成 8836 个，
    # 又慢又吃显存。所以先按长边压到 768（想更省就改小，想更清楚就改大）。
    image.thumbnail((768, 768))

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": prompt},
        ],
    }]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if verbose:
        print("[2] 模板拼出来的文本长这样（图片位置已变成 <|image_pad|>）：")
        print("    " + text.replace("\n", "\n    "))
        print(f"    图片 {original_size[0]}x{original_size[1]}"
              f" -> 缩放后 {image.size[0]}x{image.size[1]}")

    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    inputs = inputs.to(model.device)

    n_tokens = inputs["input_ids"].shape[1]
    n_image = int((inputs["input_ids"] == model.config.image_token_id).sum())
    print(f"    输入 {n_tokens} 个 token，其中图片占 {n_image} 个")

    # ========================================================================
    # 第 3 段：生成
    #
    # generate() 就是一个字一个字往外蹦，直到遇见「结束符」或写满上限。
    #   do_sample=False  每次都选概率最高的词 => 同样的输入永远得到同样的回答
    #   max_new_tokens   最多写多少，写满就被截断（不会报错）
    # ========================================================================
    t0 = time.perf_counter()
    with torch.inference_mode():        # 不记录梯度，省显存、更快
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None, top_k=None, top_p=None,
        )
    seconds = time.perf_counter() - t0

    new_tokens = output[:, inputs["input_ids"].shape[1]:]   # 只取新写出来的部分
    answer = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

    # 最后一个 token 是结束符 => 自然收尾；不是 => 被 max_new_tokens 截断
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos}
    truncated = int(output[0, -1]) not in eos_ids

    print(f"[3] 生成 {new_tokens.shape[1]} token，用时 {seconds:.1f} 秒，"
          f"{'被截断' if truncated else '自然收尾'}")
    print("-" * 70)
    print(answer)
    print("-" * 70)
    return {"answer": answer, "truncated": truncated, "tokens": int(new_tokens.shape[1])}


ask(IMAGE, PROMPT, MAX_NEW_TOKENS, verbose=True)


# ============================================================================
# 第 4 段：改一个参数，看结果怎么变
#
# 把上限从 512 改成 64，模型写到 64 个 token 就被硬停——这就是"半句话"的来源。
# 想深入一点：把 ask() 里的 thumbnail((768, 768)) 改成 (224, 224)，
# 图像 token 会从 196 掉到 49 左右，速度快了，但小结构会看不清。
# ============================================================================
print("\n[4] 同一张图、同一个问题，只把 max_new_tokens 改成 64：")
ask(IMAGE, PROMPT, 64)
