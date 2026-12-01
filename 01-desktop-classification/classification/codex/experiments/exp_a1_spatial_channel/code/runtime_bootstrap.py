"""Bootstrap the existing Windows Conda runtime without installing anything."""

from __future__ import print_function

import ctypes
import os
import sys
from pathlib import Path


def bootstrap_windows_conda_dlls():
    """Expose DLLs already present in the selected Conda environment."""
    result = {"platform": os.name, "prefix": sys.prefix, "preloaded": []}
    if os.name != "nt":
        return result

    prefix = Path(sys.prefix).resolve()
    base_prefix = prefix.parent.parent if prefix.parent.name.lower() == "envs" else prefix
    dll_dirs = [
        prefix / "Library" / "bin",
        prefix,
        prefix / "DLLs",
        base_prefix / "Library" / "bin",
    ]
    existing_dirs = [str(path) for path in dll_dirs if path.is_dir()]
    os.environ["PATH"] = os.pathsep.join(
        existing_dirs + [os.environ.get("PATH", "")]
    )
    result["dll_search_dirs"] = existing_dirs

    for candidate in (
        base_prefix / "Library" / "bin" / "libiomp5md.dll",
        prefix / "Library" / "bin" / "mkl_rt.1.dll",
    ):
        if candidate.is_file():
            ctypes.WinDLL(str(candidate))
            result["preloaded"].append(str(candidate))
    return result


def prepare_deterministic_process_environment(seed):
    """Set variables that must exist before CUDA initialization.

    PYTHONHASHSEED only becomes effective when supplied by the parent process;
    callers must separately verify that the inherited value is correct.
    """
    os.environ.setdefault("PYTHONHASHSEED", str(int(seed)))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    return {
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
    }

