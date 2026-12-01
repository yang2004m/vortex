#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/qwen
while [ ! -f environment.done ] || [ ! -f download.done ]; do sleep 20; done
PY=/root/autodl-tmp/qwen/venv/bin/python
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8
$PY smoke_test.py --mode instruct > instruct_test.log 2>&1
$PY smoke_test.py --mode embedding > embedding_test.log 2>&1
$PY -m pip check > pip_check.log 2>&1
touch verification.done
