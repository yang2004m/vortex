"""便携运行器。流程：补齐导入路径 → 进入同一 argparse 命令入口。"""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
dependencies = HERE / "cache" / "python-deps"
if dependencies.is_dir():
    sys.path.insert(1, str(dependencies))

from aurora_qwen.__main__ import main

if __name__ == "__main__":
    main()
