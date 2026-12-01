#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$TASK_ROOT"
TASK_PYTHON="${PYTHON_BIN:-python3.10}"
TASK_VENV="${AURORA_VENV:-$TASK_ROOT/../aurora_venv}"
"$TASK_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3,10), "Use Python3.10"'
if [[ ! -f "$TASK_VENV/bin/python" ]]; then
  "$TASK_PYTHON" -m venv "$TASK_VENV"
fi
"$TASK_VENV/bin/python" -m pip install --upgrade 'pip==25.0.1'
"$TASK_VENV/bin/python" -m pip install 'torch==2.5.1' 'torchvision==0.20.1' --index-url https://download.pytorch.org/whl/cu124
"$TASK_VENV/bin/python" -m pip install -r requirements.txt
"$TASK_VENV/bin/python" cloud.py verify-package
echo 'Environment installed. No model was run, no training started.'
echo "Activate later with: source \"$TASK_VENV/bin/activate\""
echo 'Next: read docs/云端启动说明.md and configure the fixed model directory.'
