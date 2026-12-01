#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "$0")" && pwd)
runtime=/hy-tmp/aurora_runtime
project=/hy-tmp/aurora_project/test3
baseline="$runtime/five-view-joint-e5-bf16-20261130/formal"
export PYTHONPATH="$run/epoch6-code" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec >> "$run/epoch6.log" 2>&1
trap 'result=$?; printf "%s\n" "$result" > "$run/epoch6.exit.tmp"; mv "$run/epoch6.exit.tmp" "$run/epoch6.exit"' EXIT

echo "$(date -Iseconds) Waiting for both epoch 5 evaluations."
while [[ ! -f "$run/continuation.exit" ]]; do
    if ! tmux has-session -t aurora-text-prompt-e5 2>/dev/null && [[ ! -f "$run/continuation.exit" ]]; then
        echo "No running epoch 5 job and no verified exit record."
        exit 1
    fi
    sleep 30
done
[[ $(cat "$run/continuation.exit") == 0 ]]
for group in within_capture_s42 global_image_s43; do
    stage="$run/formal/$group/epoch-05"
    test -s "$stage/inference/metrics.json"
    test -s "$stage/train-embedding/complete.json"
    test -s "$stage/train-instruct/complete.json"
done

python="$runtime/.venv/bin/python"
echo "$(date -Iseconds) Starting epoch 6 for both splits."
"$python" -u -m aurora_qwen.text_prompt_experiment experiment \
    "$project/data_last/split.jsonl" "$runtime/formal-global-image-s43-bf16/split.jsonl" \
    "$baseline" "$run/formal" --extend-completed --resume-after-epoch 5 --epochs 6 \
    --embedding-micro-batch 8 --instruct-micro-batch 8 --validation-only
"$python" "$run/epoch6_comparison.py" "$run/formal" "$run/epoch05-06-validation.json"
