#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
P=problems/attention_decode/loadpath
nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader
python3 -u "$P/deep.py" run --block 0 --reps 30 > "$P/results/deep_block0.log" 2>&1
python3 -u "$P/deep.py" profile --block 0 --profile-reps 5 > "$P/results/deep_profile0.log" 2>&1
tail -4 "$P/results/deep_block0.log"
tail -3 "$P/results/deep_profile0.log"
echo DEEP_JOB_OK
