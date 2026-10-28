#!/usr/bin/env bash
# In-chain vs isolated duration of every kernel (lab/chain_iso.py), nsys, cold-L2 graph replays.
# usage: bash problems/decode_layer/rebase/lab/chain_job.sh <cand.py> <tag> [reps] [shape indices]
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys)
C=$1; TAG=$2; REPS=${3:-15}; shift 3 2>/dev/null || shift $#
$NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  --force-overwrite true -o $OUT/${TAG}_nsys python3 $R/lab/chain_iso.py $C $OUT/${TAG}_nsys $REPS "$@" > $OUT/${TAG}_nsys.log 2>&1
echo "rc=$? $(grep -E '^shape|CHAIN ISO DONE|Error|error' $OUT/${TAG}_nsys.log | head -16)"
$NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${TAG}_nsys $OUT/${TAG}_nsys.nsys-rep > /dev/null 2>&1
python3 $R/lab/chain_iso.py --parse $OUT/${TAG}_nsys 2>&1 | tail -80
echo "CHAIN JOB DONE"
