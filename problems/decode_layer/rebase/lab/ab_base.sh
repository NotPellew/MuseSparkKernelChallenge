#!/usr/bin/env bash
# Block A/B vs a chosen base with its A/A copy (arms interleaved per block, same session), then merge_ab + abstat +
# per-shape vs that shape's own A/A ratio (lab/pershape_aa.py; abstat's single A/A band is blind to fixed per-shape
# A/A offsets, see GROKBOT 10-28f).
# usage: bash .../ab_base.sh <base.py> <aa.py> <outtag> <arm.py> [arm.py ...]
set -uo pipefail
R=problems/decode_layer/rebase; A=$1; AA=$2; tag=$3; shift 3
for i in $(seq 1 ${NB:-6}); do   # NB: block count (keep it even: order-stratified per-shape test)
  if (( i % 2 )); then ord=AB; else ord=BA; fi
  python3 $R/lab/ab_block.py $A $AA $R/lab/out_${tag}_aa/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" | sed "s/^/aa: /" || echo "aa block $i FAILED"
  for b in "$@"; do n=$(basename $b .py)
    python3 $R/lab/ab_block.py $A $b $R/lab/out_${tag}_$n/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" | sed "s/^/$n: /" || echo "$n block $i FAILED"
  done
done
for b in "$@"; do n=$(basename $b .py)
  python3 $R/lab/merge_ab.py $R/lab/out_${tag}_$n $R/lab/out_${tag}_aa > $R/lab/results/ab_${tag}_$n.json
  echo "== $n"; python3 dev/tools/abstat.py $R/lab/results/ab_${tag}_$n.json 2>&1 | grep -E "^blocks|VERDICT"
  (cd $R/lab && python3 pershape_aa.py out_${tag}_$n out_${tag}_aa 2>&1 | tail -13)
done
echo "AB BASE DONE $tag"
