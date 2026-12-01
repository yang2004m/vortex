"""Shared bootstrap for tests; all test writes stay under pilot_39/temporary."""

import os
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
PILOT_ROOT = TESTS_DIR.parent
CODE_DIR = PILOT_ROOT / "code"
TEMPORARY_DIR = PILOT_ROOT / "temporary"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TEMP"] = str(TEMPORARY_DIR)
os.environ["TMP"] = str(TEMPORARY_DIR)
os.environ["MPLCONFIGDIR"] = str(TEMPORARY_DIR / "matplotlib_test")

from runtime_bootstrap import bootstrap_windows_conda_dlls

bootstrap_windows_conda_dlls()

