# -*- coding: utf-8 -*-
"""下载 Qwen3-VL-Embedding-2B 到项目内目录，并封存权重 SHA。

- revision 固定为 9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda（方案 V1 §3）
- 全部写入本项目 _models/，不碰系统级 HF 缓存（沙箱只允许写工作区）
- 只取编码所需文件，不下 README 图片等无关资产
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "_models"
LOCAL_DIR = MODELS / "Qwen3-VL-Embedding-2B"
REPO_ID = "Qwen/Qwen3-VL-Embedding-2B"
REVISION = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
PROXY = "http://127.0.0.1:10808"

os.environ.setdefault("HF_HOME", str(MODELS / "hf_home"))
os.environ.setdefault("HF_HUB_CACHE", str(MODELS / "hf_home" / "hub"))
os.environ.setdefault("HTTPS_PROXY", PROXY)
os.environ.setdefault("HTTP_PROXY", PROXY)
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

ALLOW = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "modules.json",
    "1_Pooling/*",
    "scripts/*",
]


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    total = path.stat().st_size
    done = 0
    t0 = time.time()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
            done += len(block)
            if total > 1 << 30 and done % (256 << 20) < chunk:
                print(f"  hashing {done / 2**30:.1f}/{total / 2**30:.1f} GiB "
                      f"({time.time() - t0:.0f}s)", flush=True)
    return h.hexdigest()


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)
    print(f"repo={REPO_ID} revision={REVISION}", flush=True)
    print(f"local_dir={LOCAL_DIR}", flush=True)
    print(f"proxy={PROXY}", flush=True)

    from huggingface_hub import snapshot_download

    t0 = time.time()
    path = snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=str(LOCAL_DIR),
        allow_patterns=ALLOW,
        max_workers=4,
    )
    print(f"snapshot_download ok: {path} ({time.time() - t0:.0f}s)", flush=True)

    weights = LOCAL_DIR / "model.safetensors"
    if not weights.exists():
        print("FATAL: model.safetensors 缺失", flush=True)
        return 2

    size = weights.stat().st_size
    print(f"weights {size / 2**20:.1f} MiB, hashing ...", flush=True)
    digest = sha256_file(weights)
    print(f"weights sha256={digest}", flush=True)

    stamp = {
        "repo_id": REPO_ID,
        "revision": REVISION,
        "local_dir": str(LOCAL_DIR),
        "weights_sha256": digest,
        "weights_bytes": size,
        "files": sorted(p.name for p in LOCAL_DIR.rglob("*") if p.is_file()),
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (MODELS / "model_stamp.json").write_text(
        json.dumps(stamp, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote _models/model_stamp.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
