#!/usr/bin/env bash
# Exclusive lane: (1) quick single-process ablation of the load-only ceiling with the deeper prefetch, (2) multi-arm
# block screen.   bash job_ma.sh OUTDIR ARMS...
set -uo pipefail
cd "$(dirname "$0")/../../.."
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader
O=$1; shift
python3 -u problems/attention_decode/fullq8/multiarm.py run --arms "$@" --blocks 5 --reps 20 --set full8 --outdir $O
