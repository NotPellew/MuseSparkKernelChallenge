#!/usr/bin/env bash
# N independent blocks (one fresh process + prepare each), order alternating AB / BA.
# usage (repo root): bash problems/decode_layer/rebase/lab/run_blocks.sh <A.py> <B.py> <outdir> [nblocks=6] [reps=40]
A=$1; B=$2; out=$3; n=${4:-6}; reps=${5:-40}
mkdir -p "$out"
for i in $(seq 1 "$n"); do
  if (( i % 2 )); then ord=AB; else ord=BA; fi
  python3 problems/decode_layer/rebase/lab/ab_block.py "$A" "$B" "$out/block_$i.json" $ord $reps 2>&1 | grep -E "^prepare|^BAD|BLOCK DONE|Error|error" || echo "block $i FAILED"
done
echo RUN BLOCKS DONE "$out"
