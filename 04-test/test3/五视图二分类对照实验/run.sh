#!/usr/bin/env bash
set -u
run=$(cd "$(dirname "$0")" && pwd)
runtime=/hy-tmp/aurora_runtime
project=/hy-tmp/aurora_project/test3
export PYTHONPATH="$run/code" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$run"
"$runtime/.venv/bin/python" -u -m aurora_qwen.five_view_experiment "$project/data_last/split.jsonl" "$runtime/formal-global-image-s43-bf16/split.jsonl" "$run/results" --negative-budget 0.05 --detector-batch 2 > "$run/run.log" 2>&1
status=$?
printf '%s\n' "$status" > "$run/run.exit.tmp"
mv "$run/run.exit.tmp" "$run/run.exit"
exit "$status"
