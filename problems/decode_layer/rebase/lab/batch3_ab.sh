#!/usr/bin/env bash
# Block A/B vs np2c with one shared A/A, arms interleaved per block (same session).
# usage: bash .../batch3_ab.sh <outtag> <arm.py> [arm.py ...]   (arms are B sides; A = np2c; A/A arm = v_aa_np2c)
set -uo pipefail
R=problems/decode_layer/rebase; A=$R/cand_vj_np2c.py; tag=$1; shift
for i in 1 2 3 4 5 6; do
  if (( i % 2 )); then ord=AB; else ord=BA; fi
  python3 $R/lab/ab_block.py $A $R/lab/v_aa_np2c.py $R/lab/out_${tag}_aa/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" | sed "s/^/aa: /" || echo "aa block $i FAILED"
  for b in "$@"; do n=$(basename $b .py)
    python3 $R/lab/ab_block.py $A $b $R/lab/out_${tag}_$n/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" | sed "s/^/$n: /" || echo "$n block $i FAILED"
  done
done
echo BATCH3 DONE $tag
