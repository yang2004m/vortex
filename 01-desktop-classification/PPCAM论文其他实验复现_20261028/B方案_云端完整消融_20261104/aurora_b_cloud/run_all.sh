#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p runtime
exec 9>runtime/launch.lock
flock -n 9 || { echo 'Another launch is active in this package. No duplicate launch.'; exit 3; }
export AURORA_START_EPOCH="$(date +%s)"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ ! -f .venv/aurora_environment.ready ]]; then bash setup_env.sh auto; fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
.venv/bin/python -B pipeline.py "$@"
