#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "$0")" && pwd)
runtime=/hy-tmp/aurora_runtime
project=/hy-tmp/aurora_project/test3
baseline="$runtime/five-view-joint-e5-bf16-20261130/formal"
export PYTHONPATH="$run/continuation-code" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec >> "$run/continuation.log" 2>&1
trap 'result=$?; printf "%s\n" "$result" > "$run/continuation.exit.tmp"; mv "$run/continuation.exit.tmp" "$run/continuation.exit"' EXIT

echo "$(date -Iseconds) Waiting for epoch 1 evaluation to finish."
while [[ ! -f "$run/run.exit" ]]; do
    if ! tmux has-session -t aurora-text-prompt-mb8 2>/dev/null && [[ ! -f "$run/run.exit" ]]; then
        echo "The epoch 1 job is missing and has no exit record."
        exit 1
    fi
    sleep 30
done
[[ $(cat "$run/run.exit") == 0 ]]
for group in within_capture_s42 global_image_s43; do
    stage="$run/formal/$group/epoch-01"
    test -s "$stage/inference/metrics.json"
    test -s "$stage/train-embedding/complete.json"
    test -s "$stage/train-instruct/complete.json"
done

echo "$(date -Iseconds) Continuing both splits to epoch 5 at micro-batch 8."
"$runtime/.venv/bin/python" -u -m aurora_qwen.text_prompt_experiment experiment \
    "$project/data_last/split.jsonl" "$runtime/formal-global-image-s43-bf16/split.jsonl" \
    "$baseline" "$run/formal" --extend-completed --epochs 5 --embedding-micro-batch 8 --instruct-micro-batch 8
