#!/usr/bin/env bash
# np2de (empty read-only fence on 13.0) vs np2d: 13.0 SASS check, then 6 + 6 block A/B.
# usage: bash problems/decode_layer/rebase/lab/np2de_jobs.sh sass|ab
set -uo pipefail
R=problems/decode_layer/rebase; A=$R/cand_vj_np2d.py; B=$R/cand_vj_np2de.py
case $1 in
  sass) for v in d de; do D=/tmp/np2${v}_sass; rm -rf $D; mkdir -p $D
          f=$A; [ "$v" = de ] && f=$B
          TORCH_EXTENSIONS_DIR=$D/ext TRITON_CACHE_DIR=$D/triton python3 $R/lab/np2b_build_sass.py $f 2>&1 | grep -E "^prepare|BUILD|np2d\]|Error"
        done
        python3 $R/lab/arrive_check.py /tmp/np2d_sass /tmp/np2de_sass 2>&1 | tail -30
        python3 $R/lab/sass_compare.py /tmp/np2d_sass /tmp/np2de_sass 2>&1 | grep -vE "^   differs" | tail -16 ;;
  ab) for i in 1 2 3 4 5 6; do
        if (( i % 2 )); then ord=AB; else ord=BA; fi
        python3 $R/lab/ab_block.py $A $R/lab/v_aa_np2d.py $R/lab/out_aa8/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "aa block $i FAILED"
        python3 $R/lab/ab_block.py $A $B $R/lab/out_np2de/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "np2de block $i FAILED"
      done ;;
esac
echo "NP2DE JOB $1 DONE"
