# -*- coding: utf-8 -*-
"""对当前代码、文本库与结果做一次不可变快照（无 git 环境下的版本管理）。

用法：python tools/make_snapshot.py v001_20261111
产物：versions/<label>/ 下的副本 + manifest.json（逐文件 SHA-256 + 模型戳 + 时间）
后续修改请另建版本目录，不要改动已快照目录。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE_DIRS = ["src", "tests", "bank", "tools"]
INCLUDE_FILES = ["pytest.ini", "README.md"]
# 工作区根的文档（与项目目录同级）
WORKSPACE_DOCS = ["方案V1.md", "log/001.md", "log/002.md", "revise/001.md", "revise/002.md", "revise/003.md"]
RESULT_DIRS = ["runs/p0_smoke", "runs/p1_stageA"]
REVIEW_FILES = ["review/pair_review.html", "review/pair_review_items.json"]
TEXT_SUFFIXES = {".py", ".json", ".md", ".ini", ".html", ".txt", ".jsonl"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    label = sys.argv[1] if len(sys.argv) > 1 else time.strftime("snap_%Y%m%d_%H%M%S")
    dest = ROOT.parent / "versions" / label
    if dest.exists():
        print(f"FATAL: {dest} 已存在，拒绝覆盖", flush=True)
        return 2
    dest.mkdir(parents=True)

    copied: list[dict] = []

    def add(src: Path, rel: Path) -> None:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        copied.append({"path": str(rel).replace("\\", "/"), "bytes": src.stat().st_size,
                       "sha256": sha256(src)})

    for d in INCLUDE_DIRS:
        base = ROOT / d
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in TEXT_SUFFIXES and "__pycache__" not in p.parts:
                add(p, Path(d) / p.relative_to(base))
    for f in INCLUDE_FILES:
        p = ROOT / f
        if p.exists():
            add(p, Path(f))
    for rel in RESULT_DIRS + REVIEW_FILES:
        p = ROOT / rel
        if not p.exists():
            continue
        if p.is_dir():
            for sub in sorted(p.rglob("*")):
                if sub.is_file():
                    add(sub, Path(rel) / sub.relative_to(p))
        else:
            add(p, Path(rel))
    for rel in WORKSPACE_DOCS:
        p = ROOT.parent / rel
        if p.exists():
            add(p, Path(rel))

    stamp_path = ROOT / "_models" / "model_stamp.json"
    stamp = json.loads(stamp_path.read_text(encoding="utf-8")) if stamp_path.exists() else {}

    manifest = {
        "label": label,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "project_root": str(ROOT),
        "model_stamp": stamp,
        "note": "快照后不得修改本目录；后续改动另建 label。",
        "files": copied,
        "n_files": len(copied),
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"snapshot {label}: {len(copied)} files -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
