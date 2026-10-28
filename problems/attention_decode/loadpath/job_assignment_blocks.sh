#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
P=problems/attention_decode/loadpath
for i in 1 2 3 4; do
  timeout 300 python3 -u "$P/assignment.py" --block "$i" --reps 24 > "$P/results/assignment_block${i}.log" 2>&1
  tail -3 "$P/results/assignment_block${i}.log"
done
python3 -u "$P/assignment_analyze.py" --blocks 0 1 2 3 4 > "$P/results/assignment_ab.log" 2>&1
tail -30 "$P/results/assignment_ab.log"
echo ASSIGNMENT_BLOCKS_OK
