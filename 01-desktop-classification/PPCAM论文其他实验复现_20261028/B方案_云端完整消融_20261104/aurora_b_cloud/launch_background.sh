#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p launch_logs
LOG="launch_logs/$(date +%Y%m%d_%H%M%S).log"
nohup bash run_all.sh "$@" > "$LOG" 2>&1 < /dev/null &
PID=$!
printf 'Background PID: %s\nLog: %s\nView progress: tail -n 30 "%s"\n' "$PID" "$LOG" "$LOG"
