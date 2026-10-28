#!/usr/bin/env bash
# np2f (np2d + F1: boundary1 in the o-projection sk2 epilogue) pieces. usage: .../np2f_jobs.sh check|spans|soak|ab|san
set -uo pipefail
R=problems/decode_layer/rebase; C=$R/cand_vj_np2f.py; B=$R/cand_vj_np2d.py; OUT=$R/lab/results/fusion
case $1 in
  check) python3 $R/lab/san_f1.py $C 2>&1 | grep -E "^F1|SAN F1|Error|error" | tail -20
         python3 $R/lab/san_f2.py $C 2>&1 | grep -E "SAN F2|BAD|Error" | tail -3
         python3 $R/gate_vj.py $C 2>&1 | grep -E "np2f\]|np2d\]|np2\]|guards|GATE|FAIL|BAD|Error" ;;
  spans) NSYS=$(command -v nsys)
         for v in np2d np2f np2db; do f=$B; [ "$v" = np2f ] && f=$C
           $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
             --force-overwrite true -o $OUT/f1_${v}_nsys python3 $R/lab/fusion_driver.py $f $OUT/f1_${v}_nsys nsys 20 > $OUT/f1_${v}_nsys.log 2>&1
           echo "$v rc=$? $(grep -E 'OUTPUT CHECK|ok=False' $OUT/f1_${v}_nsys.log | head -2)"
           $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/f1_${v}_nsys $OUT/f1_${v}_nsys.nsys-rep > /dev/null 2>&1
         done
         python3 $R/lab/ablate_compare.py $OUT f1_np2d f1_np2f f1_np2db 2>&1 | tail -16 ;;
  soak) SOAK_REPS=300 python3 $R/soak_vj.py $C 2>&1 | grep -E "^shape|interleaved|guards|SOAK|FAIL|Error" | cut -c1-200
        python3 $R/lab/soak_change.py $C 150 2>&1 | grep -E "^shape|guards|SOAK|FAIL|Error" | cut -c1-200 ;;
  ab) for i in 1 2 3 4 5 6; do
        if (( i % 2 )); then ord=AB; else ord=BA; fi
        python3 $R/lab/ab_block.py $B $R/lab/v_aa_np2d.py $R/lab/out_aa9/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "aa block $i FAILED"
        python3 $R/lab/ab_block.py $B $C $R/lab/out_np2f/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "np2f block $i FAILED"
      done ;;
  san) for tool in synccheck memcheck racecheck; do
         echo "== $tool"
         compute-sanitizer --tool $tool --print-limit 10 --kernel-name regex=sk2_kernel python3 $R/lab/san_f1.py $C 2>&1 | grep -E "ERROR SUMMARY|RACECHECK SUMMARY|error detected|hazard|SAN F1" | sort | uniq -c | head -8
       done ;;
esac
echo "NP2F JOB $1 DONE"
