"""调用本地 Qwen3-VL-Embedding-2B：图像/文本 -> 2048 维向量 -> 余弦相似度。

模型自带官方 `scripts/qwen3_vl_embedding.py`（Qwen3VLForEmbedding + 官方
instruction / min_pixels / max_pixels / last-token pooling + L2 归一化），本脚本
直接导入它，不重写模型逻辑。

用法（在 D:\\success 下）：
    .venv\\Scripts\\python.exe qwen_call_demo_20261119\\embedding_demo.py ^
        --image qwen_call_demo_20261119\\samples\\sample_N0001.png

默认 8-bit（RTX 2060 6 GB 放得下 fp16 权重 4.25 GB，但余量不够跑 batch）；
显存 >= 8 GB 时用 --fp16 可复现研究里的 fp16 数值。
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "Qwen3-VL-Embedding-2B"
INSTRUCTION = "Represent the user's input."

DEFAULT_CAPTIONS = [
    "一条明亮的极光弧带从画面下部中央伸向右上角，中段有明显折弯，末端变宽变亮。",
    "画面中央有一个闭合的螺旋状极光涡旋。",
    "夜空中只有均匀的暗背景，没有任何极光结构。",
    "极光带近似水平地横穿天顶，亮度沿走向基本均匀。",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen3-VL-Embedding-2B demo")
    p.add_argument("--image", required=True)
    p.add_argument("--texts", nargs="*", default=DEFAULT_CAPTIONS)
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--fp16", action="store_true", help="fp16 全精度（需要 >= 8 GB 显存）")
    p.add_argument("--max-pixels", type=int, default=1024 * 32 * 32)
    p.add_argument("--json-out", default="")
    return p.parse_args()


def load_official(model_dir: Path):
    script = model_dir / "scripts" / "qwen3_vl_embedding.py"
    if not script.exists():
        raise SystemExit(f"缺少官方脚本: {script}")
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding_official", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    args = parse_args()
    image_path = Path(args.image).resolve()
    if not image_path.exists():
        raise SystemExit(f"找不到图像: {image_path}")

    official = load_official(Path(args.model))
    model_dir = str(args.model)

    t0 = time.perf_counter()
    # 官方 Qwen3VLEmbedder.__init__ 结尾固定调用 .to(device)，而 bitsandbytes 的
    # 8-bit 模型不允许 .to()。因此这里按官方实现等价地组装对象：模型/处理器各建一次，
    # 其余（instruction、min/max_pixels、chat template、last-token pooling、L2）
    # 全部复用官方类的方法。
    emb = official.Qwen3VLEmbedder.__new__(official.Qwen3VLEmbedder)
    emb.max_length = 8192
    emb.min_pixels = 4 * 32 * 32
    emb.max_pixels = args.max_pixels
    emb.total_pixels = 10 * 768 * 32 * 32
    emb.fps = 1
    emb.num_frames = 64
    emb.max_frames = 64
    emb.default_instruction = INSTRUCTION

    if args.fp16:
        mode = "fp16"
        emb.model = official.Qwen3VLForEmbedding.from_pretrained(
            model_dir, trust_remote_code=True, torch_dtype=torch.float16,
            attn_implementation="sdpa",
        ).to("cuda").eval()
    else:
        mode = "int8"
        emb.model = official.Qwen3VLForEmbedding.from_pretrained(
            model_dir, trust_remote_code=True,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map="cuda", attn_implementation="sdpa",
        ).eval()

    emb.processor = official.Qwen3VLProcessor.from_pretrained(
        model_dir, padding_side="right",
    )
    load_s = time.perf_counter() - t0

    with Image.open(image_path) as im:
        image = im.convert("RGB")

    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    e_img = emb.process([{"image": image, "instruction": INSTRUCTION}], normalize=True)
    e_txt = emb.process([{"text": t, "instruction": INSTRUCTION} for t in args.texts],
                        normalize=True)
    enc_s = time.perf_counter() - t1

    e_img = e_img.float().cpu().numpy()
    e_txt = e_txt.float().cpu().numpy()
    cos = (e_img @ e_txt.T)[0]
    order = np.argsort(-cos)

    print("=" * 78)
    print(f"image     : {image_path}  {image.size[0]}x{image.size[1]}")
    print(f"model     : {Path(args.model).name}  [{mode}]")
    print(f"dim       : {e_img.shape[1]}   image norm: {np.linalg.norm(e_img):.4f}   "
          f"text norm: {np.linalg.norm(e_txt, axis=1).mean():.4f}")
    print(f"load      : {load_s:.1f}s   encode: {enc_s:.2f}s   "
          f"peak VRAM: {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GiB")
    print("-" * 78)
    print("image <-> caption cosine (sorted):")
    for rank, i in enumerate(order, 1):
        print(f"  {rank}. {cos[i]:+.4f}  {args.texts[i]}")
    print("-" * 78)
    print("text <-> text cosine:")
    sim = e_txt @ e_txt.T
    n = len(args.texts)
    for i in range(n):
        for j in range(i + 1, n):
            print(f"  T{i + 1} vs T{j + 1}: {sim[i, j]:+.4f}")
    print("=" * 78)

    if args.json_out:
        import json
        Path(args.json_out).write_text(json.dumps({
            "model": Path(args.model).name, "mode": mode,
            "image": str(image_path), "dim": int(e_img.shape[1]),
            "captions": args.texts,
            "cosine": [round(float(c), 6) for c in cos],
            "ranked": [int(i) for i in order],
            "text_text": [[round(float(v), 6) for v in row] for row in sim],
            "load_seconds": round(load_s, 2), "encode_seconds": round(enc_s, 2),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.json_out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
