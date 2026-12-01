#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON_BIN:-}"
if [[ -z "$PY" ]]; then
  for candidate in python python3 /root/miniconda3/bin/python /root/miniconda3/envs/pytorch/bin/python /opt/conda/bin/python; do
    if command -v "$candidate" >/dev/null 2>&1; then PY="$(command -v "$candidate")"; break; fi
  done
fi
if [[ -z "$PY" ]]; then echo 'No Python found. Activate your cloud Python environment or set PYTHON_BIN=/absolute/path/python.' >&2; exit 2; fi
"$PY" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Use Python 3.10-3.12: " + sys.version'
if [[ ! -x .venv/bin/python ]]; then "$PY" -m venv .venv; fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); print(torch.__version__, torch.cuda.get_device_name(0))'
echo 'Environment ready: .venv/bin/python'
