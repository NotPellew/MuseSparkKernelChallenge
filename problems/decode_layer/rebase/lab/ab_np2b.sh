#!/usr/bin/env bash
# Block A/B vs np2b (the safe base after fence stress 0393) with one shared A/A, arms interleaved per block (same
# session), then merge_ab + abstat + per-shape vs A/A for each arm.
# usage: bash .../ab_np2b.sh <outtag> <arm.py> [arm.py ...]   (A = np2b; A/A arm = v_aa_np2b)
set -uo pipefail
R=problems/decode_layer/rebase; A=$R/cand_vj_np2b.py; tag=$1; shift
for i in 1 2 3 4 5 6; do
  if (( i % 2 )); then ord=AB; else ord=BA; fi
  python3 $R/lab/ab_block.py $A $R/lab/v_aa_np2b.py $R/lab/out_${tag}_aa/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" | sed "s/^/aa: /" || echo "aa block $i FAILED"
  for b in "$@"; do n=$(basename $b .py)
    python3 $R/lab/ab_block.py $A $b $R/lab/out_${tag}_$n/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" | sed "s/^/$n: /" || echo "$n block $i FAILED"
  done
done
for b in "$@"; do n=$(basename $b .py)
  python3 $R/lab/merge_ab.py $R/lab/out_${tag}_$n $R/lab/out_${tag}_aa > $R/lab/results/ab_${tag}_$n.json
  echo "== $n"; python3 dev/tools/abstat.py $R/lab/results/ab_${tag}_$n.json 2>&1 | grep -E "^blocks|VERDICT"
  (cd $R/lab && python3 pershape_aa.py out_${tag}_$n out_${tag}_aa 2>&1 | tail -13)
done
echo "AB NP2B DONE $tag"
