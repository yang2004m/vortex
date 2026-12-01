#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/qwen
export PIP_NO_CACHE_DIR=1
PY=/root/autodl-tmp/qwen/venv/bin/python
$PY -m pip install 'https://download-r2.pytorch.org/whl/cu126/torch-2.8.0%2Bcu126-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=ce6e6a1f4803ad62d1fe51cec3fe5ca14bcd8bc7cace7b09d5590f8147fa16ad' 'https://download.pytorch.org/whl/cu126/torchvision-0.23.0%2Bcu126-cp312-cp312-manylinux_2_28_x86_64.whl' --index-url https://mirrors.aliyun.com/pypi/simple
$PY -m pip install transformers==4.57.6 'qwen-vl-utils>=0.0.14' accelerate pillow numpy -i https://mirrors.aliyun.com/pypi/simple
$PY -m pip freeze > requirements.lock.txt
$PY -c "import torch,transformers; print(torch.__version__,transformers.__version__); print(torch.cuda.get_device_name(),torch.cuda.is_bf16_supported())"
touch environment.done
