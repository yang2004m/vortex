#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
MODE="${1:-auto}"
if [[ "$MODE" == auto ]]; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
  if [[ "$GPU_NAME" == *5090* || "$GPU_NAME" == *Blackwell* ]]; then MODE=blackwell; else MODE=ada; fi
fi
case "$MODE" in
  blackwell) TORCH=2.7.1; VISION=0.22.1; CHANNEL=cu128 ;;
  ada) TORCH=2.5.1; VISION=0.20.1; CHANNEL=cu124 ;;
  *) echo 'Use: bash setup_env.sh auto|ada|blackwell'; exit 2 ;;
esac
if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
export PIP_DISABLE_PIP_VERSION_CHECK=1
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install "torch==$TORCH" "torchvision==$VISION" --index-url "https://download.pytorch.org/whl/$CHANNEL"
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'import torch,torchvision,transformers; print(torch.__version__,torchvision.__version__,transformers.__version__); from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel; from runtime import environment; print(environment())'
printf '%s\n' "$MODE torch=$TORCH torchvision=$VISION $CHANNEL" > .venv/aurora_environment.ready
