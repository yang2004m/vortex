"""Run the isolated ECPR v2 protocol. All exceptions propagate as failures."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ecpr_v2.pipeline import main

if __name__ == "__main__":
    main()
