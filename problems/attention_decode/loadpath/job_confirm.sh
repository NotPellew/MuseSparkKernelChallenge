#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
P=problems/attention_decode/loadpath
EXP="$1"
case "$EXP" in yield|merge) ;; *) echo "usage: $0 yield|merge" >&2; exit 2;; esac
for i in 1 2 3 4; do
  timeout 300 python3 -u "$P/${EXP}.py" --block "$i" --reps 24 > "$P/results/${EXP}_block${i}.log" 2>&1
  tail -3 "$P/results/${EXP}_block${i}.log"
done
python3 -u "$P/confirm_analyze.py" "$EXP" --blocks 0 1 2 3 4 > "$P/results/${EXP}_ab.log" 2>&1
tail -35 "$P/results/${EXP}_ab.log"
echo CONFIRM_${EXP}_OK
