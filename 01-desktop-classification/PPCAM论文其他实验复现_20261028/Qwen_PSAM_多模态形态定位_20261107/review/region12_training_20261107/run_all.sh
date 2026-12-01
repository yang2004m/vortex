#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DATA_ROOT="${1:?usage: bash run_all.sh DATASET_ROOT ASSETS_ROOT TEXT_MODEL}"
ASSETS_ROOT="${2:?usage: bash run_all.sh DATASET_ROOT ASSETS_ROOT TEXT_MODEL}"
TEXT_MODEL="${3:?usage: bash run_all.sh DATASET_ROOT ASSETS_ROOT TEXT_MODEL}"
cd "$ROOT"
python -m region12.prepare \
  --dataset-root "$DATA_ROOT" \
  --assets-root "$ASSETS_ROOT" \
  --text-model "$TEXT_MODEL" \
  --output "$ROOT/prepared"
python -m region12.train \
  --prepared "$ROOT/prepared" \
  --output "$ROOT/runs/region12_screen" \
  --seeds 26 27 28
