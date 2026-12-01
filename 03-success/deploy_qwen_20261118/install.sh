#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/qwen
export PIP_NO_CACHE_DIR=1
export HF_HOME=/root/autodl-tmp/qwen/cache/huggingface
export MODELSCOPE_CACHE=/root/autodl-tmp/qwen/cache/modelscope
/root/miniconda3/bin/python -m venv /root/autodl-tmp/qwen/venv
PY=/root/autodl-tmp/qwen/venv/bin/python
$PY -m pip install -U pip -i https://mirrors.aliyun.com/pypi/simple
$PY -m pip install modelscope requests -i https://mirrors.aliyun.com/pypi/simple
nohup $PY -u download.py > download.log 2>&1 &
echo $! > download.pid
$PY -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
$PY -m pip install transformers==4.57.6 'qwen-vl-utils>=0.0.14' accelerate pillow numpy -i https://mirrors.aliyun.com/pypi/simple
$PY -m pip freeze > requirements.lock.txt
$PY -c "import torch,transformers; print(torch.__version__,transformers.__version__); print(torch.cuda.get_device_name(),torch.cuda.is_bf16_supported())"
touch environment.done
