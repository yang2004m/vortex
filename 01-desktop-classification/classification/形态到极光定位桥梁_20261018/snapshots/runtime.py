"""Local provenance, atomic persistence, and fail-closed process exclusion."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import random
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        handle.write(json_bytes(value))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def local_path(root, value):
    root = Path(root).absolute()
    path = (root / value).absolute()
    # lexical path validation avoids sandbox-specific final-path API failures.
    if os.path.commonpath((str(root), str(path))) != str(root) or ".." in Path(value).parts:
        raise ValueError(f"Output or manifest path escapes experiment root: {value}")
    return path


def file_entry(root, path):
    path = Path(path).absolute()
    return {"path": str(path), "relative_path": str(path.relative_to(root)) if path.is_relative_to(root) else None,
            "sha256": sha256(path), "bytes": path.stat().st_size}


def _manifest_records(value):
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        records = list(value.get("records", []))
        for group in value.get("groups", {}).values():
            records.extend(group if isinstance(group, list) else group.get("records", []))
        return records
    raise ValueError("Manifest must contain records or groups")


def frozen_scope_paths(root):
    paths = set()
    for name in ("code", "utils", "assets", "vendor"):
        paths.update(path for path in (root / name).rglob("*") if path.is_file()
                     and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo")
                     and ".tmp-" not in path.name)
    paths.update((root / "checks").glob("*.py"))
    paths.update(root.glob("*.md"))
    paths.update(root.glob("*.ps1"))
    paths.update((root / "data").glob("*.json"))
    return paths


def create_binding(root, protocol, p1_path="review/p1_acceptance.json"):
    root = Path(root).absolute()
    target = root / "results/binding.json"
    if target.exists():
        raise FileExistsError("Binding is immutable; use existing verification rather than rebinding")
    p1 = local_path(root, p1_path)
    accepted = read_json(p1)
    if str(accepted.get("status", "")).lower() not in ("pass", "passed"):
        raise RuntimeError("Independent P1 PASS is required before binding")
    paths = frozen_scope_paths(root) | {root / "protocol.json", p1}
    paths.update(root / "review" / name for name in (
        "m1_acceptance.json", "m1_acceptance.md", "model_design.md", "synthetic_design.md", "report_contract.md"))
    teacher_path = root / "assets/teacher_asset_manifest.json"
    teacher = read_json(teacher_path)
    paths.add(teacher_path)
    paths.update(local_path(root / "assets", item["path"]) for item in teacher["files"])
    for manifest_path in sorted((root / "data").glob("*.json")):
        paths.add(manifest_path)
        for record in _manifest_records(read_json(manifest_path)):
            if not record.get("sha256") or record.get("bytes") is None:
                raise ValueError(f"Input record needs SHA256 and bytes: {record.get('path')}")
            path = Path(record["path"])
            if not path.is_absolute():
                path = root / path
            if path.absolute() in paths:
                continue
            if sha256(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
                raise RuntimeError(f"Manifest input signature mismatch: {path}")
            paths.add(path.absolute())
    binding = {"schema_version": 1, "created_utc": utc_now(), "root": str(root),
               "p1_path": str(p1), "p1_sha256": sha256(p1), "protocol_sha256": sha256(root / "protocol.json"),
               "frozen_scope_paths": sorted(str(p.relative_to(root)) for p in frozen_scope_paths(root)),
               "files": [file_entry(root, p) for p in sorted(paths, key=str)]}
    atomic_json(target, binding)
    return binding


def verify_binding(root):
    root = Path(root).absolute()
    path = root / "results/binding.json"
    binding = read_json(path)
    if binding["root"] != str(root):
        raise RuntimeError("Binding root differs; no relocation or hash bypass permitted")
    if sha256(binding["p1_path"]) != binding["p1_sha256"]:
        raise RuntimeError("P1 signature mismatch")
    if sorted(str(p.relative_to(root)) for p in frozen_scope_paths(root)) != binding["frozen_scope_paths"]:
        raise RuntimeError("Frozen code/assets/vendor/data input set changed (added or removed files)")
    for item in binding["files"]:
        source = Path(item["path"])
        if not source.is_file() or source.stat().st_size != item["bytes"] or sha256(source) != item["sha256"]:
            raise RuntimeError(f"Bound input changed: {source}")
    return binding, sha256(path)


def seed_all(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def model_state_hash(model, trainable_only=False):
    digest = hashlib.sha256()
    state = dict(model.named_parameters()) if trainable_only else model.state_dict()
    for name, tensor in sorted(state.items()):
        if trainable_only and not tensor.requires_grad:
            continue
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def process_identity(pid):
    """Return living process identity. Permission uncertainty is an error."""
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None
        return {"pid": pid}
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:
            return None
        raise PermissionError(f"Cannot establish PID {pid} liveness (Windows error {error}); refuse to start")
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        if code.value != 259:
            return None
        created, exited, user, system = (wintypes.FILETIME() for _ in range(4))
        if not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(user), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"pid": int(pid), "creation_filetime": (created.dwHighDateTime << 32) | created.dwLowDateTime}
    finally:
        kernel.CloseHandle(handle)


class ProcessLock:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "results/pipeline.lock.json"
        self.owned = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        process_path = self.root / "process.json"
        if process_path.exists():
            previous = read_json(process_path)
            if previous.get("pid") and previous["pid"] != os.getpid():
                living = process_identity(int(previous["pid"]))
                if living is not None and ("creation_filetime" not in previous or living.get("creation_filetime") == previous["creation_filetime"]):
                    raise RuntimeError(f"Recorded pipeline PID {previous['pid']} is still alive; duplicate start forbidden")
        if self.path.exists():
            old = read_json(self.path)
            living = process_identity(int(old["pid"]))
            if living is not None and ("creation_filetime" not in old or living.get("creation_filetime") == old["creation_filetime"]):
                raise RuntimeError(f"Original pipeline PID {old['pid']} remains active; duplicate start forbidden")
            archive = self.root / "results/lock_history"
            archive.mkdir(exist_ok=True)
            os.rename(self.path, archive / f"exited-{time.time_ns()}.json")
        self.identity = {**process_identity(os.getpid()), "started_utc": utc_now(), "host": socket.gethostname(),
                         "python": sys.executable, "command": sys.argv}
        with self.path.open("xb") as handle:
            handle.write(json_bytes(self.identity))
        self.owned = True
        return self

    def __exit__(self, kind, value, trace):
        if self.owned:
            archive = self.root / "results/lock_history"
            archive.mkdir(exist_ok=True)
            record = {**self.identity, "released_utc": utc_now(), "outcome": "error" if kind else "released"}
            atomic_json(archive / f"released-{time.time_ns()}.json", record)
            self.path.unlink()
