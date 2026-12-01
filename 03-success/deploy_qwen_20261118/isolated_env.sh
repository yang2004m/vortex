#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/qwen
/root/miniconda3/bin/python -m venv /root/autodl-tmp/qwen/venv
PY=/root/autodl-tmp/qwen/venv/bin/python
export PIP_NO_CACHE_DIR=1
$PY -u prefetch_wheels.py
$PY -m pip install --no-deps wheels/*.whl
$PY -m pip install torch==2.7.1 torchvision==0.22.1 transformers==4.57.6 'qwen-vl-utils>=0.0.14' accelerate pillow numpy --find-links wheels -i https://mirrors.aliyun.com/pypi/simple
$PY -m pip freeze > requirements.lock.txt
$PY -c "import torch,transformers; from transformers import Qwen3VLForConditionalGeneration; print(torch.__version__,transformers.__version__); print(torch.cuda.get_device_name(),torch.cuda.is_bf16_supported())"
touch environment.done
