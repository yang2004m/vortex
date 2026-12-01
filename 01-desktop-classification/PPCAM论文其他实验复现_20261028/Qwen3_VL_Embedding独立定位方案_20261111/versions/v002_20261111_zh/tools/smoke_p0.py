# -*- coding: utf-8 -*-
"""P0 冒烟：真实模型加载 + 单图/批次一致性 + 显存峰值（方案 V1 §9 L2）。

不训练、不改权重；只回答四个问题：
1. 6 GB 显存能否装下 2B（bf16）并完成一次前向；
2. 输出是否 2048 维、L2 范数是否为 1、有无 NaN；
3. 单条与同 batch 内重复样本是否数值一致（padding 不污染池化）；
4. 真实单图耗时与峰值显存是多少。
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_pylibs"))

MODEL_DIR = ROOT / "_models" / "Qwen3-VL-Embedding-2B"
WRAPPER = MODEL_DIR / "scripts" / "qwen3_vl_embedding.py"
DATA = Path(
    r"C:\Users\DeepLearningGroup\Desktop\classification\PPCAM论文其他实验复现_20261028"
    r"\Qwen_PSAM_多模态形态定位_20261107\review\区域文本真实形态12类_20261107\dataset\images"
)
OUT = ROOT / "runs" / "p0_smoke"

IMAGES = [
    "spiral_g02_dim.png",
    "fold_g02_dim.png",
    "curl_g01_dim.png",
    "diffuse_patch_g01_dim.png",
]


def main() -> int:
    import numpy as np
    import torch
    from PIL import Image

    from src.qwen_adapter import QwenEmbeddingAdapter

    OUT.mkdir(parents=True, exist_ok=True)
    result: dict = {"stage": "P0", "ok": False}

    free, total = torch.cuda.mem_get_info()
    result["vram_before_gb"] = round(free / 2**30, 2)
    result["vram_total_gb"] = round(total / 2**30, 2)
    print(f"VRAM free {free / 2**30:.2f} / {total / 2**30:.2f} GiB", flush=True)

    adapter = QwenEmbeddingAdapter(
        model_dir=str(MODEL_DIR),
        wrapper_path=str(WRAPPER),
        max_pixels=512 * 32 * 32,
    )
    t0 = time.time()
    adapter.load()
    torch.cuda.synchronize()
    result["load_seconds"] = round(time.time() - t0, 2)
    free_after, _ = torch.cuda.mem_get_info()
    result["vram_after_load_gb"] = round(free_after / 2**30, 2)
    result["adapter"] = adapter.stats()
    print(f"loaded in {result['load_seconds']}s, VRAM free {free_after / 2**30:.2f} GiB", flush=True)

    torch.cuda.reset_peak_memory_stats()

    # 1) 文本
    t0 = time.time()
    tvec = adapter.embed_texts(["A single shallow curve carries the band without a return."])
    result["text_seconds"] = round(time.time() - t0, 3)
    result["text_shape"] = list(tvec.shape)
    result["text_norm"] = round(float((tvec ** 2).sum() ** 0.5), 6)

    # 2) 单张图像
    img0 = Image.open(DATA / IMAGES[0]).convert("RGB")
    t0 = time.time()
    v_single = adapter.embed_images([img0])
    result["image_seconds"] = round(time.time() - t0, 3)
    result["image_shape"] = list(v_single.shape)
    result["image_norm"] = round(float((v_single ** 2).sum() ** 0.5), 6)

    # 3) 同 batch 内重复 + 两张不同图，比较与单条是否一致
    t0 = time.time()
    v_batch = adapter.embed_images([img0, img0])
    result["batch2_seconds"] = round(time.time() - t0, 3)
    result["batch_repeat_max_abs_diff"] = float(abs(v_batch[0] - v_batch[1]).max())
    result["single_vs_batch_max_abs_diff"] = float(abs(v_single[0] - v_batch[0]).max())

    # 4) 四张不同图顺次编码
    t0 = time.time()
    vecs = []
    per_image = []
    for name in IMAGES:
        img = Image.open(DATA / name).convert("RGB")
        s = time.time()
        vecs.append(adapter.embed_images([img])[0])
        per_image.append({"image": name, "seconds": round(time.time() - s, 3)})
    result["four_images_seconds"] = round(time.time() - t0, 2)
    result["per_image"] = per_image
    stacked = np.asarray(vecs)
    result["four_norms"] = [round(float((v ** 2).sum() ** 0.5), 6) for v in vecs]
    sims = stacked @ stacked.T
    result["pairwise_sim"] = [[round(float(x), 4) for x in row] for row in sims]

    result["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    result["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    result["ok"] = True
    result["adapter_final"] = adapter.stats()

    (OUT / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        (OUT / "failure.json").parent.mkdir(parents=True, exist_ok=True)
        (OUT / "failure.json").write_text(
            json.dumps({"stage": "P0", "ok": False, "traceback": tb}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        sys.exit(1)
