"""Write-safety and provenance helpers restricted to the EXP-A1 root."""

from __future__ import print_function

import hashlib
import json
import os
import subprocess
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = (EXPERIMENT_ROOT / "outputs").resolve()
REPORT_ROOT = (EXPERIMENT_ROOT / "reports").resolve()
TEMPORARY_ROOT = (EXPERIMENT_ROOT / "temporary").resolve()


def ensure_within(path, root):
    resolved = Path(path).resolve()
    resolved_root = Path(root).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError:
        raise RuntimeError("Path escapes allowed root: {}".format(resolved))
    return resolved


def create_unique_directory(path, root):
    path = ensure_within(path, root)
    path.mkdir(parents=True, exist_ok=False)
    return path


def file_sha256(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def atomic_text(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        if text and not text.endswith("\n"):
            handle.write("\n")
    os.replace(str(temporary), str(path))


def atomic_json(path, value):
    atomic_text(
        path,
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
    )


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def project_root():
    return EXPERIMENT_ROOT.parents[2]


def git_status(cwd=None):
    cwd = str(cwd or project_root())
    completed = subprocess.run(
        ["git", "status", "--short"],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace")
    if completed.returncode != 0:
        raise RuntimeError("git status failed: {}".format(stderr.strip()))
    return stdout


def git_branch(cwd=None):
    cwd = str(cwd or project_root())
    completed = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace")
    if completed.returncode != 0:
        raise RuntimeError("git branch failed: {}".format(stderr.strip()))
    return stdout.strip()


def tracked_diff_names(cwd=None):
    cwd = str(cwd or project_root())
    completed = subprocess.run(
        ["git", "diff", "--name-status"],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace")
    if completed.returncode != 0:
        raise RuntimeError("git diff failed: {}".format(stderr.strip()))
    rows = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        rows.append({"status": parts[0], "path": parts[-1]})
    return rows


def validate_tracked_diff(allowed_deletions):
    actual = tracked_diff_names()
    expected = sorted(str(value).replace("\\", "/") for value in allowed_deletions)
    actual_deleted = sorted(
        row["path"].replace("\\", "/")
        for row in actual
        if row["status"] == "D"
    )
    other = [row for row in actual if row["status"] != "D"]
    if actual_deleted != expected or other:
        raise RuntimeError(
            "Unknown tracked modifications: deletions={}, other={}".format(
                actual_deleted, other
            )
        )
    return actual


def load_merged_config(path):
    path = Path(path).resolve()
    child = load_json(path)
    extends = child.pop("extends", None)
    if not extends:
        return child
    parent = load_json(path.parent / extends)
    merged = dict(parent)
    for key, value in child.items():
        merged[key] = value
    return merged


def config_sha256(config):
    encoded = json.dumps(
        config, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().upper()


def atomic_torch_save(torch_module, payload, destination, temporary_root):
    destination = Path(destination).resolve()
    temporary_root = ensure_within(temporary_root, TEMPORARY_ROOT)
    temporary_root.mkdir(parents=True, exist_ok=True)
    temporary = temporary_root / (destination.name + ".writing")
    if temporary.exists():
        raise RuntimeError("Stale temporary checkpoint exists: {}".format(temporary))
    torch_module.save(payload, str(temporary))
    ensure_within(destination, OUTPUT_ROOT)
    os.replace(str(temporary), str(destination))
    return {
        "path": str(destination),
        "size_bytes": int(destination.stat().st_size),
        "sha256": file_sha256(destination),
    }
