"""Filesystem, Git, and SHA256 guards for PILOT-39-SMOKE."""

from __future__ import print_function

import hashlib
import json
import os
import subprocess
from pathlib import Path


EXPECTED_BRANCH = "ppcam-experiment-expansion"
AUTHORIZED_TRACKED_DELETIONS = (
    "CODEX_AUDIT_ONLY_INSTRUCTION_V2.md",
    "COMMENTED_EXPERIMENTS_VERIFIED.md",
    "EXPERIMENT_CANDIDATE_MATRIX.csv",
    "PAPER_CODE_MISMATCH_RISKS.md",
    "PPCAM_CODE_STRUCTURE.md",
    "PPCAM_EXPERIMENT_PLAN.md",
)


class IntegrityError(RuntimeError):
    pass


def _resolved(path):
    return Path(path).resolve()


def ensure_within(path, allowed_root):
    candidate = _resolved(path)
    root = _resolved(allowed_root)
    try:
        common = Path(os.path.commonpath([str(candidate), str(root)]))
    except ValueError:
        raise IntegrityError("Path is on a different volume: {}".format(candidate))
    if common != root:
        raise IntegrityError("Path escapes allowed root: {}".format(candidate))
    return candidate


def safe_output_path(output_dir, relative_path):
    output_root = _resolved(output_dir)
    target = ensure_within(output_root / relative_path, output_root)
    if target == output_root:
        raise IntegrityError("A file path, not the output directory itself, is required")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def hash_manifest(named_paths):
    manifest = {}
    for logical_name, path in named_paths:
        resolved = _resolved(path)
        if not resolved.is_file():
            raise IntegrityError("Required input is missing: {}".format(resolved))
        manifest[logical_name] = {
            "path": str(Path(path).absolute()),
            "resolved_path": str(resolved),
            "size_bytes": resolved.stat().st_size,
            "sha256": sha256_file(resolved),
        }
    return manifest


def compare_hash_manifests(before, after):
    if set(before) != set(after):
        return False, ["manifest key set changed"]
    differences = []
    for key in sorted(before):
        for field in ("resolved_path", "size_bytes", "sha256"):
            if before[key].get(field) != after[key].get(field):
                differences.append("{}:{} changed".format(key, field))
    return not differences, differences


def _run_git(project_root, args):
    # Git for Windows accepts the MSYS path /dev/null here; the DOS device
    # name NUL is rejected by some Git builds as an invalid exclude file.
    command = ["git", "-c", "core.excludesFile=/dev/null"] + list(args)
    process = subprocess.run(
        command,
        cwd=str(_resolved(project_root)),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout = process.stdout.decode("utf-8", errors="replace")
    stderr = process.stderr.decode("utf-8", errors="replace")
    if process.returncode != 0:
        raise IntegrityError(
            "Git command failed ({}): {}".format(process.returncode, stderr.strip())
        )
    return command, stdout, stderr


def parse_porcelain_z(raw_bytes):
    records = []
    if not raw_bytes:
        return records
    fields = raw_bytes.split(b"\0")
    for field in fields:
        if not field:
            continue
        text = field.decode("utf-8", errors="surrogateescape")
        if len(text) < 4 or text[2] != " ":
            raise IntegrityError("Unexpected porcelain record: {!r}".format(text))
        records.append({"status": text[:2], "path": text[3:].replace("\\", "/")})
    return records


def git_state(project_root):
    project_root = _resolved(project_root)
    branch_command, branch, branch_stderr = _run_git(
        project_root, ["branch", "--show-current"]
    )
    branch = branch.strip()

    tracked_command = [
        "git",
        "-c",
        "core.excludesFile=/dev/null",
        "status",
        "--porcelain=v1",
        "-z",
        "-uno",
    ]
    tracked_process = subprocess.run(
        tracked_command,
        cwd=str(project_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if tracked_process.returncode != 0:
        raise IntegrityError(
            "Tracked Git status failed: {}".format(
                tracked_process.stderr.decode("utf-8", errors="replace").strip()
            )
        )
    tracked_records = parse_porcelain_z(tracked_process.stdout)

    full_command, full_stdout, full_stderr = _run_git(project_root, ["status", "--short"])
    return {
        "project_root": str(project_root),
        "branch": branch,
        "branch_command": branch_command,
        "branch_stderr": branch_stderr,
        "tracked_command": tracked_command,
        "tracked_records": tracked_records,
        "tracked_stderr": tracked_process.stderr.decode("utf-8", errors="replace"),
        "full_command": full_command,
        "full_status": full_stdout,
        "full_stderr": full_stderr,
    }


def validate_git_state(state):
    if state["branch"] != EXPECTED_BRANCH:
        raise IntegrityError(
            "Unexpected branch: {!r}; expected {!r}".format(
                state["branch"], EXPECTED_BRANCH
            )
        )
    expected = {(" D", path) for path in AUTHORIZED_TRACKED_DELETIONS}
    actual = {(item["status"], item["path"]) for item in state["tracked_records"]}
    if actual != expected:
        unknown = sorted(actual - expected)
        missing = sorted(expected - actual)
        raise IntegrityError(
            "Tracked state differs from the authorized six deletions; unknown={}, missing={}".format(
                unknown, missing
            )
        )
    return True


def format_git_state(state):
    lines = [
        "branch: {}".format(state["branch"]),
        "tracked_records: {}".format(json.dumps(state["tracked_records"], ensure_ascii=False)),
        "full_status:",
        state["full_status"].rstrip(),
    ]
    if state.get("branch_stderr") or state.get("tracked_stderr") or state.get("full_stderr"):
        lines.extend(
            [
                "stderr:",
                (state.get("branch_stderr", "") + state.get("tracked_stderr", "") + state.get("full_stderr", "")).rstrip(),
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def write_json(path, payload):
    target = Path(path)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def directory_is_empty(path):
    root = Path(path)
    return root.is_dir() and next(root.iterdir(), None) is None


def artifact_manifest(output_dir, exclude_names=("artifact_manifest.json",)):
    root = _resolved(output_dir)
    artifacts = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name in exclude_names:
            continue
        artifacts.append(
            {
                "relative_path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {"artifact_count": len(artifacts), "artifacts": artifacts}
