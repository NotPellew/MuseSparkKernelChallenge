#!/usr/bin/env bash
# np2d (F2: boundary2 in the unpooler sk2 epilogue) validation pieces, most important first.
# usage: bash problems/decode_layer/rebase/lab/np2d_jobs.sh check|spans|soak|ab|san
set -uo pipefail
R=problems/decode_layer/rebase; C=$R/cand_vj_np2d.py; B=$R/cand_vj_np2c.py; OUT=$R/lab/results/fusion
case $1 in
  check) python3 $R/lab/san_f2.py $C 2>&1 | grep -E "^F2|SAN F2|Error|error" | tail -20
         python3 $R/gate_vj.py $C 2>&1 | grep -E "np2d\]|np2\]|guards|GATE|FAIL|BAD|Error" ;;
  spans) NSYS=$(command -v nsys)
         for v in np2c np2d np2cb; do f=$C; [ "$v" = np2d ] || f=$B
           $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
             --force-overwrite true -o $OUT/f2_${v}_nsys python3 $R/lab/fusion_driver.py $f $OUT/f2_${v}_nsys nsys 20 > $OUT/f2_${v}_nsys.log 2>&1
           echo "$v rc=$? $(grep -E 'OUTPUT CHECK|ok=False' $OUT/f2_${v}_nsys.log | head -2)"
           $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/f2_${v}_nsys $OUT/f2_${v}_nsys.nsys-rep > /dev/null 2>&1
         done
         python3 $R/lab/ablate_compare.py $OUT f2_np2c f2_np2d f2_np2cb 2>&1 | tail -16 ;;
  soak) SOAK_REPS=300 python3 $R/soak_vj.py $C 2>&1 | grep -E "^shape|interleaved|guards|SOAK|FAIL|Error" | cut -c1-200
        python3 $R/lab/soak_change.py $C 150 2>&1 | grep -E "^shape|guards|SOAK|FAIL|Error" | cut -c1-200 ;;
  ab) for i in 1 2 3 4 5 6; do
        if (( i % 2 )); then ord=AB; else ord=BA; fi
        python3 $R/lab/ab_block.py $B $R/lab/v_aa_np2c.py $R/lab/out_aa7/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "aa block $i FAILED"
        python3 $R/lab/ab_block.py $B $C $R/lab/out_np2d/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "np2d block $i FAILED"
      done ;;
  san) for tool in synccheck memcheck racecheck; do
         echo "== $tool"
         compute-sanitizer --tool $tool --print-limit 10 --kernel-name regex=sk2_kernel python3 $R/lab/san_f2.py $C 2>&1 | grep -E "ERROR SUMMARY|RACECHECK SUMMARY|error detected|hazard|SAN F2" | sort | uniq -c | head -8
       done ;;
esac
echo "NP2D JOB $1 DONE"
