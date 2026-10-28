#!/usr/bin/env bash
# Block A/B of np2b vs several candidates with one shared A/A (dev/kb/infra.md A/B protocol): per block, A/A then each
# candidate, order AB / BA alternating; then merge_ab + abstat per candidate.
# usage: bash problems/decode_layer/gemm_largeT/ab_multi.sh <tag> <nblocks> <cand.py>...
set -uo pipefail
R=problems/decode_layer/rebase; G=problems/decode_layer/gemm_largeT; TAG=$1; NB=$2; shift 2
B=$R/cand_vj_np2b.py; OUT=$G/results/ab_$TAG; mkdir -p $OUT/aa
for i in $(seq 1 $NB); do
  if (( i % 2 )); then ord=AB; else ord=BA; fi
  python3 $R/lab/ab_block.py $B $R/lab/v_aa_np2b.py $OUT/aa/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" || echo "aa block $i FAILED"
  for C in "$@"; do
    n=$(basename $C .py); mkdir -p $OUT/$n
    python3 $R/lab/ab_block.py $B $C $OUT/$n/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" || echo "$n block $i FAILED"
  done
done
for C in "$@"; do
  n=$(basename $C .py); echo "===== $n vs np2b"
  python3 $R/lab/merge_ab.py $OUT/$n $OUT/aa > $OUT/$n.json && python3 dev/tools/abstat.py $OUT/$n.json --json $OUT/$n.verdict.json 2>&1 | tail -22
done
echo "AB MULTI DONE"
