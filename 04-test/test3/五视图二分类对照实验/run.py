"""Run the isolated experiment against the neighboring original model assets."""

from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE / "code"))
sys.path.insert(1, str(PROJECT / "code" / "Qwen_Model_Kit" / "examples"))

from aurora_qwen.five_view_experiment import main


if __name__ == "__main__":
    if "--config" not in sys.argv[1:]:
        sys.argv.extend(["--config", str(PROJECT / "code" / "aurora_qwen" / "config.toml")])
    main()
