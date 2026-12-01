#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
runtime=/hy-tmp/aurora_runtime
project=/hy-tmp/aurora_project/test3
old="$runtime/five-view-joint-e5-bf16-20261130"
export PYTHONPATH="$here/code" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec >> "$here/queue.log" 2>&1
trap 'result=$?; printf "%s\n" "$result" > "$here/queue.exit.tmp"; mv "$here/queue.exit.tmp" "$here/queue.exit"' EXIT

printf '%s Waiting for the original five-epoch experiment.\n' "$(date -Iseconds)"
while [[ ! -f "$old/formal.exit" ]]; do
    if ! tmux has-session -t aurora-joint-e5 2>/dev/null; then
        echo "Original experiment is absent and has no verified exit record."
        exit 1
    fi
    sleep 45
done
if [[ $(cat "$old/formal.exit") != 0 || ! -f "$old/formal/completed.json" ]]; then
    echo "Original experiment did not complete successfully."
    exit 1
fi
for group in within_capture_s42 global_image_s43; do
    for epoch in 01 02 03 04 05; do
        test -s "$old/formal/$group/epoch-$epoch/inference/metrics.json"
    done
    test -s "$old/formal/$group/epoch-05/inference/test.jsonl"
done

python="$runtime/.venv/bin/python"
source="$project/data_last/split.jsonl"
shuffled="$runtime/formal-global-image-s43-bf16/split.jsonl"
printf '%s Original experiment completed. Starting the new GPU smoke test.\n' "$(date -Iseconds)"
"$python" -u -m aurora_qwen.text_prompt_experiment experiment "$source" "$shuffled" \
    "$old/formal" "$here/smoke" --epochs 1 --pilot > "$here/smoke.log" 2>&1
test -f "$here/smoke/completed.json"
printf '%s Smoke test completed. Starting both formal split experiments.\n' "$(date -Iseconds)"
"$python" -u -m aurora_qwen.text_prompt_experiment experiment "$source" "$shuffled" \
    "$old/formal" "$here/formal" --epochs 5 > "$here/formal.log" 2>&1
test -f "$here/formal/completed.json"
printf '%s New experiment completed.\n' "$(date -Iseconds)"
