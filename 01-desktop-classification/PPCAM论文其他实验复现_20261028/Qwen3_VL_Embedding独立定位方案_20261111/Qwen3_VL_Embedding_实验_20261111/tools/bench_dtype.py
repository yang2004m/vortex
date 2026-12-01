# -*- coding: utf-8 -*-
"""对比 bf16 / fp16 在 RTX 2060（Turing, SM7.5）上的真实吞吐。

Turing 没有原生 bf16 张量核心，torch 可能走模拟路径导致极慢；
若 fp16 明显更快且数值一致，方案 V1 的 "BF16 前向" 需要按实测改写并记账。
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
NAMES = ["spiral_g02_dim.png", "fold_g02_dim.png", "curl_g01_dim.png"]
OUT = ROOT / "runs" / "p0_smoke" / "dtype_bench.json"


def bench(dtype: str, batch: int = 1) -> dict:
    import numpy as np
    import torch
    from PIL import Image

    from src.qwen_adapter import QwenEmbeddingAdapter

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    free_before, _ = torch.cuda.mem_get_info()

    adapter = QwenEmbeddingAdapter(model_dir=str(MODEL_DIR), wrapper_path=str(WRAPPER), dtype=dtype)
    t0 = time.time()
    adapter.load()
    load_s = time.time() - t0

    imgs = [Image.open(DATA / n).convert("RGB") for n in NAMES]
    # 暖机（不计时）
    adapter.embed_images(imgs[:1])
    torch.cuda.synchronize()

    t0 = time.time()
    vecs = []
    if batch == 1:
        for im in imgs:
            vecs.append(adapter.embed_images([im])[0])
    else:
        for im in imgs:
            vecs.append(adapter.embed_images([im] * batch)[0])
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    out = {
        "dtype": dtype,
        "batch": batch,
        "load_seconds": round(load_s, 2),
        "seconds_per_forward": round(elapsed / len(imgs), 3),
        "seconds_per_image_effective": round(elapsed / (len(imgs) * batch), 3),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "vram_free_before_gb": round(free_before / 2**30, 2),
        "norms": [round(float(np.linalg.norm(v)), 6) for v in vecs],
        "vecs": [v.astype(np.float32).tolist() for v in vecs],
    }
    del adapter
    torch.cuda.empty_cache()
    return out


def main() -> int:
    import torch

    cap = torch.cuda.get_device_capability()
    results = {"device": torch.cuda.get_device_name(0), "capability": list(cap),
               "bf16_supported": bool(torch.cuda.is_bf16_supported()), "runs": []}
    print(f"device={results['device']} capability={cap} bf16_supported={results['bf16_supported']}", flush=True)

    for dtype, batch in (("bfloat16", 1), ("float16", 1), ("float16", 4)):
        try:
            r = bench(dtype, batch)
            print(f"{dtype:9s} batch={batch}  {r['seconds_per_forward']:.2f}s/forward  "
                  f"peak {r['peak_memory_gb']:.2f} GiB", flush=True)
            results["runs"].append(r)
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"{dtype:9s} batch={batch}  FAILED {type(exc).__name__}: {exc}", flush=True)
            results["runs"].append({"dtype": dtype, "batch": batch, "error": tb})

    # 同图跨精度一致性
    ok = [r for r in results["runs"] if "vecs" in r]
    if len(ok) >= 2:
        import numpy as np
        a = np.asarray(ok[0]["vecs"]); b = np.asarray(ok[-1]["vecs"])
        results["cross_dtype_max_abs_diff"] = float(abs(a - b).max())
        results["cross_dtype_cosine_gap"] = float(abs((a * b).sum(1) - 1).max())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
