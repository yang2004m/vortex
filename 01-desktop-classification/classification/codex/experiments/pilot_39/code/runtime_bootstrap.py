"""Bootstrap the existing Windows Conda runtime without installing anything."""

from __future__ import print_function

import ctypes
import os
import sys
from pathlib import Path


def bootstrap_windows_conda_dlls():
    """Expose and preload DLLs already present in the active Conda installation.

    The local Python 3.7 environment stores ``libiomp5md.dll`` in the base
    installation while NumPy and Pillow live in the ``torch`` environment.
    This function only changes the current process environment and loads
    existing files; it never copies, installs, or modifies dependencies.
    """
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
    current_path = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join(existing_dirs + [current_path])
    result["dll_search_dirs"] = existing_dirs

    preload_candidates = [
        base_prefix / "Library" / "bin" / "libiomp5md.dll",
        prefix / "Library" / "bin" / "mkl_rt.1.dll",
    ]
    for candidate in preload_candidates:
        if candidate.is_file():
            ctypes.WinDLL(str(candidate))
            result["preloaded"].append(str(candidate))
    return result

