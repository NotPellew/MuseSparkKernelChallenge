#!/usr/bin/env bash
# Label-swapped block A/B: candidate in the A slot, np2b in the B slot (and the A/A as v_aa_np2b vs np2b), to separate
# a slot / load-order effect from the candidate's own effect. Ratios come out as np2b / cand.
# usage: bash problems/decode_layer/gemm_largeT/ab_swap.sh <tag> <nblocks> <cand.py>
set -uo pipefail
R=problems/decode_layer/rebase; G=problems/decode_layer/gemm_largeT; TAG=$1; NB=$2; C=$3
B=$R/cand_vj_np2b.py; OUT=$G/results/abswap_$TAG; mkdir -p $OUT/aa $OUT/ab
for i in $(seq 1 $NB); do
  if (( i % 2 )); then ord=AB; else ord=BA; fi
  python3 $R/lab/ab_block.py $R/lab/v_aa_np2b.py $B $OUT/aa/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" || echo "aa block $i FAILED"
  python3 $R/lab/ab_block.py $C $B $OUT/ab/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" || echo "ab block $i FAILED"
done
echo "===== swapped: np2b(B) / cand(A)"; python3 $R/lab/merge_ab.py $OUT/ab $OUT/aa > $OUT/ab.json && python3 dev/tools/abstat.py $OUT/ab.json 2>&1 | tail -16
echo "===== swapped A/A alone"; python3 $R/lab/merge_ab.py $OUT/aa > $OUT/aa_only.json && python3 dev/tools/abstat.py $OUT/aa_only.json 2>&1 | tail -14
echo "AB SWAP DONE"
