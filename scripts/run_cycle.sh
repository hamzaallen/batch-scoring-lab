#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/projects/batch-scoring-lab"          # cron starts in $HOME
mkdir -p logs
LOG=logs/cycle.log

exec 9>logs/cycle.lock                          # overlap protection
if ! flock -n 9; then
    echo "$(date -Is) previous run still active, skipping" >> "$LOG"
    exit 0
fi

echo "=== $(date -Is) start" >> "$LOG"
if "$HOME/.local/bin/uv" run python src/bsl/cycle.py >> "$LOG" 2>&1; then
    echo "=== $(date -Is) ok" >> "$LOG"
else
    echo "=== $(date -Is) FAILED (exit $?)" >> "$LOG"
    exit 1
fi