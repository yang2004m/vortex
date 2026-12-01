#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/qwen/scheme_comparison_20261118
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
PY=/root/autodl-tmp/qwen/scheme_comparison_20261118/venv/bin/python
$PY -u features.py embedding > features_embedding.log 2>&1
$PY -u probe5_readout.py > probe5.log 2>&1
$PY -u probe3_contours.py > probe3.log 2>&1
$PY -u probe2_relations.py instruct > probe2_instruct.log 2>&1
$PY -u probe2_relations.py embedding > probe2_embedding.log 2>&1
touch new_stage1.done
