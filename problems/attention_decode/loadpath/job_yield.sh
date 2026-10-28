#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
P=problems/attention_decode/loadpath
nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader
python3 -u "$P/yield.py" --block 0 --reps 30 > "$P/results/yield_block0.log" 2>&1
python3 -u "$P/deep.py" profile --block 0 --profile-name profile --profile-reps 1 > "$P/results/deep_profile0_yieldbase.log" 2>&1
python3 -u "$P/deep.py" profile --block 0 --profile-name profile128 --profile-reps 1 > "$P/results/deep_profile128_v1.log" 2>&1
tail -3 "$P/results/yield_block0.log"
tail -3 "$P/results/deep_profile0_yieldbase.log"
tail -3 "$P/results/deep_profile128_v1.log"
echo YIELD_JOB_OK
