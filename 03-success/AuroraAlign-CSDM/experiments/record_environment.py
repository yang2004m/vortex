"""Record the exact environment / library versions used by CSDM."""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdm_utils.common import P, ensure_dirs, save_json  # noqa: E402


def main() -> None:
    p = ensure_dirs()
    import matplotlib
    import numpy as np
    import pandas as pd
    import scipy
    import sklearn
    import torch
    import transformers
    import yaml
    from PIL import __version__ as pil_version

    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 3)
        if torch.cuda.is_available() else None,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "pyyaml": yaml.__version__,
        "pillow": pil_version,
        "transformers": transformers.__version__,
        "encoder": "Qwen3-VL-Embedding-2B (frozen)",
    }
    save_json(p["out_metadata"] / "environment.json", info)
    lines = [f"{k}: {v}" for k, v in info.items()]
    (p["out_metadata"] / "environment.txt").write_text("\n".join(lines), encoding="utf-8")
    (p["out_metadata"] / "README.md").write_text(
        "# data/metadata\n\n"
        "- `protocol_summary.json`：Phase 0 的计数/泄漏/编码器锁定摘要；\n"
        "- `compatibility_standardized.csv`：39,648 条 M/P/X/U 相容性（原样保留）；\n"
        "- `chosen_projection.json`：Phase 2 每折内层验证选中的公共子空间（供 D2/D4 使用）；\n"
        "- `environment.json` / `environment.txt`：运行环境与库版本。\n"
        "- 所有 `.npy` 子空间矩阵在 `data/subspaces/fold_f/`，由训练折区域估计。\n",
        encoding="utf-8")
    print("ENV_OK")


if __name__ == "__main__":
    main()
