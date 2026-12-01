#!/bin/bash
set -euo pipefail
TASK=/root/autodl-tmp/qwen/scheme_comparison_20261118
mkdir -p "$TASK"
/root/miniconda3/bin/python -m venv "$TASK/venv"
echo /root/autodl-tmp/qwen/venv/lib/python3.12/site-packages > "$TASK/venv/lib/python3.12/site-packages/qwen_runtime.pth"
export PIP_NO_CACHE_DIR=1
"$TASK/venv/bin/python" -m pip install numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 scikit-learn==1.7.2 matplotlib==3.10.8 scikit-image==0.25.2 tabulate -i https://mirrors.aliyun.com/pypi/simple
"$TASK/venv/bin/python" -c 'import torch,numpy,pandas,sklearn,scipy; print(torch.__version__,torch.cuda.is_available(),numpy.__version__)'
"$TASK/venv/bin/python" -m pip freeze > "$TASK/requirements.lock.txt"
touch "$TASK/environment.done"
