#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
if [[ ! -x .venv/bin/python ]]; then bash setup_env.sh; fi
set +e
.venv/bin/python -u -m mm.pipeline run "$@"
code=$?
set -e
if [[ "$code" -eq 75 ]]; then echo 'PAUSED safely. Use status, then explicit --resume RUN_ID when ready.'; fi
exit "$code"
