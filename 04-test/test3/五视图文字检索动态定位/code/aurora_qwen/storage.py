"""持久化与溯源。数据流：记录或数组 → 临时文件 → 原子提交。"""

import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image


def atomic_write(path: Path, write):
    """同目录提交，避免中断留下半个 JSON 或索引文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            write(handle)
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def json_dump(path: Path, value):
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic_write(path, lambda handle: handle.write(payload.encode("utf-8")))


def jsonl_dump(path: Path, rows):
    def write(handle):
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            handle.write(line.encode("utf-8"))
    atomic_write(path, write)


def json_read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def jsonl_read(path: Path):
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("每行须为 JSON 对象")
                except ValueError as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
                yield row


def save_npz(path: Path, **arrays):
    atomic_write(path, lambda handle: np.savez_compressed(handle, **arrays))


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def stable_digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def model_stamp(path: Path) -> dict:
    """小配置做内容哈希；大权重用文件尺寸和修改时间标识本地版本。"""
    files = {}
    if not path.is_dir():
        raise FileNotFoundError(path)
    for file in sorted(path.rglob("*")):
        if file.is_file() and file.suffix in {".json", ".py", ".txt", ".safetensors", ".bin"}:
            files[file.relative_to(path).as_posix()] = (
                digest(file) if file.stat().st_size < 16 * 1024**2
                else [file.stat().st_size, file.stat().st_mtime_ns]
            )
    return {"path": str(path), "files": files}


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def observation_date(name: str) -> str | None:
    match = re.search(r"(\d{8})G\d{6}", name, flags=re.IGNORECASE)
    return match[1] if match else None
