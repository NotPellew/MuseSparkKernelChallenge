#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
P=problems/attention_decode/loadpath
nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,temperature.gpu --format=csv
for block in 0 1 2; do
  python3 -u "$P/run.py" --block "$block" --reps 15 --production > "$P/results/block${block}.log" 2>&1
  tail -3 "$P/results/block${block}.log"
done
echo LOADPATH_BLOCKS_OK
