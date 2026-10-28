#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
P=problems/attention_decode/loadpath
nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader
python3 -u "$P/merge.py" --block 0 --reps 30 > "$P/results/merge_block0.log" 2>&1
tail -4 "$P/results/merge_block0.log"
echo MERGE_JOB_OK
