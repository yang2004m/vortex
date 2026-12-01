"""Default entry point for the isolated v2 protocol (see README_V2.md)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    sys.path.insert(0, str(ROOT / "src"))
    from ecpr_v2.pipeline import main as run
    run()


if __name__ == "__main__":
    main()
