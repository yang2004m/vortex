#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/qwen/aurora_audit_20261118
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=12
while [ ! -f generation.done ]; do sleep 20; done
/root/autodl-tmp/qwen/venv/bin/python -u compare.py > compare.log 2>&1
touch all.done
