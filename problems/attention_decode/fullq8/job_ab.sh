#!/usr/bin/env bash
# Exclusive lane: block A/B of a candidate vs hard3.   bash job_ab.sh CAND.py SET OUTDIR [BLOCKS] [REPS]
set -uo pipefail
cd "$(dirname "$0")/../../.."
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader
python3 -u problems/attention_decode/fullq8/ab_fq8.py run "$1" --set "$2" --outdir "$3" --blocks "${4:-5}" --reps "${5:-24}"
