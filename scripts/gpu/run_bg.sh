#!/usr/bin/env bash
# Server: run a long job detached, logging to logs/<name>.log.
#   scripts/gpu/run_bg.sh <name> <command...>
# Uses tmux if available (reattach: tmux attach -t <name>), else nohup.
# Jobs are resumable by design (results keyed by config hash): after a
# disconnection or deallocation, run the same command again.
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: $0 <name> <command...>"; exit 1; }
name=$1; shift
cd "$(dirname "$0")/../.."
mkdir -p logs
log="logs/$name.log"
cmd="source scripts/gpu/env.sh && $(printf '%q ' "$@")"
if command -v tmux >/dev/null; then
  tmux new-session -d -s "$name" "bash -lc $(printf '%q' "$cmd >> $log 2>&1")"
  echo "started in tmux session '$name'; log: ~/ucronia/$log; attach: tmux attach -t $name"
else
  nohup bash -lc "$cmd" >> "$log" 2>&1 &
  echo "started with nohup (pid $!); log: ~/ucronia/$log"
fi
echo "resume after a disconnection: scripts/gpu/run_bg.sh $name $(printf '%q ' "$@")"
