# -*- coding: utf-8 -*-
"""从 ModelScope 拉取 Qwen3-VL-Embedding-2B，并用 HF 的 LFS SHA-256 校验。

背景：经本机代理访问 huggingface.co 的 LFS 只有约 0.15 MB/s（4.25 GB ≈ 8 小时），
而 ModelScope 直连约 3 MB/s（≈ 25 分钟），且其 model.safetensors 的 SHA-256
与 HF LFS oid 完全一致（c73fa9caeddeb3ff...）。因此镜像下载 + 原始 SHA 校验。

特性：分块 Range 续传、每块重试、整文件 SHA-256 校验、失败即非零退出。
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "_models" / "Qwen3-VL-Embedding-2B"
BASE = "https://www.modelscope.cn/models/Qwen/Qwen3-VL-Embedding-2B/resolve/master/"
HF_REVISION = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"

# HF LFS oid（权威校验值），来源：HF tree API 的 lfs.oid
WEIGHTS_SHA = "c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1"

FILES = [
    "config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "modules.json",
    "1_Pooling/config.json",
    "scripts/qwen3_vl_embedding.py",
]
WEIGHTS = "model.safetensors"

CHUNK = 8 << 20          # 8 MiB
RETRIES = 6


def opener() -> urllib.request.OpenerDirector:
    # 镜像直连，显式禁用代理，避免被本地代理再次拖慢
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch_index(op) -> dict[str, tuple[int, str]]:
    """用 ModelScope 的文件 API 取大小与 SHA-256（该端点不支持 HEAD）。"""
    url = (
        "https://www.modelscope.cn/api/v1/models/Qwen/Qwen3-VL-Embedding-2B"
        "/repo/files?Revision=master&Recursive=true"
    )
    with op.open(url, timeout=60) as r:
        data = json.loads(r.read())
    files = (data.get("Data") or {}).get("Files") or []
    index: dict[str, tuple[int, str]] = {}
    for f in files:
        if f.get("Type") != "blob":
            continue
        path = f.get("Path")
        size = f.get("Size")
        sha = f.get("Sha256")
        if path and isinstance(size, int) and sha:
            index[str(path)] = (int(size), str(sha))
    return index


def download(op, rel: str, index: dict[str, tuple[int, str]], expected_sha: str | None, label: str) -> bool:
    if rel not in index:
        print(f"FATAL: {rel} 不在镜像文件清单里", flush=True)
        return False
    total, mirror_sha = index[rel]
    url = BASE + rel
    dest = LOCAL / rel
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size == total:
        print(f"skip {rel} (already complete)", flush=True)
        return True

    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > total:
        part.unlink()
        have = 0
    if have:
        print(f"resume {rel} at {have / 2**20:.0f}/{total / 2**20:.0f} MiB", flush=True)
    else:
        print(f"start  {rel} ({total / 2**20:.1f} MiB)", flush=True)

    t0 = time.time()
    start_bytes = have
    last_report = have

    while have < total:
        end = min(have + CHUNK, total) - 1
        ok = False
        for attempt in range(RETRIES):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={have}-{end}"})
                with op.open(req, timeout=120) as r:
                    if r.status not in (200, 206):
                        raise RuntimeError(f"status {r.status}")
                    block = r.read()
                if len(block) != end - have + 1:
                    raise RuntimeError(f"short read {len(block)}")
                with part.open("ab") as fh:
                    fh.write(block)
                have += len(block)
                ok = True
                break
            except Exception as exc:
                wait = min(2 ** attempt, 20)
                print(f"  retry {rel} off={have} ({type(exc).__name__}: {str(exc)[:60]}) wait {wait}s", flush=True)
                time.sleep(wait)
        if not ok:
            print(f"FATAL: {rel} 在偏移 {have} 处反复失败", flush=True)
            return False

        if have - last_report >= 256 << 20 or have == total:
            dt = max(time.time() - t0, 1e-6)
            speed = (have - start_bytes) / 2**20 / dt
            eta_min = ((total - have) / 2**20 / speed) / 60 if speed > 0 else -1
            print(f"  {label} {have / 2**20:7.0f}/{total / 2**20:.0f} MiB  "
                  f"{speed:5.2f} MB/s  ETA {eta_min:5.1f} min", flush=True)
            last_report = have

    part.replace(dest)

    if expected_sha:
        print(f"  verifying {rel} ...", flush=True)
        h = hashlib.sha256()
        with dest.open("rb") as fh:
            while True:
                b = fh.read(16 << 20)
                if not b:
                    break
                h.update(b)
        digest = h.hexdigest()
        if digest != expected_sha:
            print(f"FATAL: {rel} SHA 不匹配\n  got {digest}\n  exp {expected_sha}", flush=True)
            return False
        print(f"  {rel} SHA OK", flush=True)
    return True


def main() -> int:
    op = opener()
    LOCAL.mkdir(parents=True, exist_ok=True)
    index = fetch_index(op)
    print(f"mirror index: {len(index)} files", flush=True)

    for rel in FILES:
        if not download(op, rel, index, None, "file"):
            return 2

    weights_sha = index.get(WEIGHTS, (0, ""))[1]
    if weights_sha != WEIGHTS_SHA:
        print(f"FATAL: 镜像权重 SHA 与 HF LFS oid 不一致\n  mirror {weights_sha}\n  hf     {WEIGHTS_SHA}",
              flush=True)
        return 4

    if not download(op, WEIGHTS, index, WEIGHTS_SHA, "weights"):
        return 3

    stamp = {
        "repo_id": "Qwen/Qwen3-VL-Embedding-2B",
        "hf_revision": HF_REVISION,
        "source": "modelscope-mirror (SHA verified against HF LFS oid)",
        "local_dir": str(LOCAL),
        "weights_sha256": WEIGHTS_SHA,
        "weights_bytes": (LOCAL / WEIGHTS).stat().st_size,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (ROOT / "_models" / "model_stamp.json").write_text(
        json.dumps(stamp, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("DONE: wrote _models/model_stamp.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
