"""Run every EXP-A1 unittest and persist a machine-readable result."""

from __future__ import print_function

import argparse
import io
import json
import os
import sys
import time
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from runtime_bootstrap import (
    bootstrap_windows_conda_dlls,
    prepare_deterministic_process_environment,
)

PARENT_HASH_SEED = os.environ.get("PYTHONHASHSEED")
prepare_deterministic_process_environment(26)
DLL_BOOTSTRAP = bootstrap_windows_conda_dlls()

from integrity import EXPERIMENT_ROOT, TEMPORARY_ROOT, atomic_json, atomic_text, ensure_within


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests-dir", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    tests_dir = ensure_within(args.tests_dir, EXPERIMENT_ROOT)
    if PARENT_HASH_SEED != "26":
        raise RuntimeError(
            "PYTHONHASHSEED=26 must be inherited before interpreter startup; got {}".format(
                PARENT_HASH_SEED
            )
        )
    started = time.time()
    suite = unittest.defaultTestLoader.discover(
        str(tests_dir), pattern="test_*.py", top_level_dir=str(tests_dir)
    )
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    output = stream.getvalue()
    print(output, end="")
    report = {
        "status": "passed" if result.wasSuccessful() else "failed",
        "tests_run": int(result.testsRun),
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "duration_seconds": time.time() - started,
        "parent_pythonhashseed": PARENT_HASH_SEED,
        "dll_bootstrap": DLL_BOOTSTRAP,
        "test_directory": str(tests_dir),
    }
    TEMPORARY_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_text(TEMPORARY_ROOT / "unit_tests_latest.txt", output)
    atomic_json(TEMPORARY_ROOT / "unit_tests_latest.json", report)
    if not result.wasSuccessful():
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

