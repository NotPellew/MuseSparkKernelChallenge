#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
P=problems/attention_decode/loadpath
nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader
python3 -u "$P/assignment.py" --block 0 --reps 30 > "$P/results/assignment_block0.log" 2>&1
python3 -u "$P/deep.py" profile --block 0 --profile-name profile --profile-reps 5 > "$P/results/deep_profile0_v2.log" 2>&1
python3 -u "$P/deep.py" profile --block 0 --profile-name profile900 --profile-reps 5 > "$P/results/deep_profile900_v2.log" 2>&1
tail -3 "$P/results/assignment_block0.log"
tail -3 "$P/results/deep_profile0_v2.log"
tail -3 "$P/results/deep_profile900_v2.log"
echo ASSIGNMENT_JOB_OK
