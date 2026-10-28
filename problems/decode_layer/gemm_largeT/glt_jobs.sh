#!/usr/bin/env bash
# gemm_largeT candidate validation (box, judge image).  usage: bash problems/decode_layer/gemm_largeT/glt_jobs.sh <cand.py> gate|spans|ab|soak|san
set -uo pipefail
R=problems/decode_layer/rebase; G=problems/decode_layer/gemm_largeT; C=$1; B=$R/cand_vj_np2b.py
N=$(basename $C .py); OUT=$G/results/$N; mkdir -p $OUT
case $2 in
  gate) python3 $R/gate_vj.py $C 2>&1 | grep -E "glt\]|np2\]|guards|GATE|FAIL|BAD|Error" ;;
  spans)
    F=$R/lab/results/fusion; NSYS=$(command -v nsys); tags=()
    for c in base cand; do
      if [ $c = base ]; then V=$B; else V=$C; fi
      tag=glt_${N}_$c
      $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
        --force-overwrite true -o $F/${tag}_nsys python3 $R/lab/fusion_driver.py $V $F/${tag}_nsys nsys 20 > $F/${tag}_nsys.log 2>&1
      echo "$tag rc=$? $(grep -E 'OUTPUT CHECK' $F/${tag}_nsys.log | head -1) bad: $(grep -c 'ok=False' $F/${tag}_nsys.log)"
      grep -E "glt\]|Error" $F/${tag}_nsys.log | head -3
      $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $F/${tag}_nsys $F/${tag}_nsys.nsys-rep > /dev/null 2>&1
      tags+=($tag)
    done
    python3 $R/lab/ablate_compare.py $F "${tags[@]}" 2>&1 | tail -16
    for t in "${tags[@]}"; do python3 $R/lab/fusion_analyze.py $F $t 2>&1 | grep -E "^### verify (16|32)|\| (pr|un|o) " ; done ;;
  ab) for i in 1 2 3 4 5 6; do
        if (( i % 2 )); then ord=AB; else ord=BA; fi
        python3 $R/lab/ab_block.py $B $R/lab/v_aa_np2b.py $OUT/aa/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "aa block $i FAILED"
        python3 $R/lab/ab_block.py $B $C $OUT/ab/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "ab block $i FAILED"
      done
      python3 $R/lab/merge_ab.py $OUT/ab $OUT/aa > $OUT/ab.json && python3 dev/tools/abstat.py $OUT/ab.json 2>&1 | tail -24 ;;
  soak) SOAK_REPS=300 python3 $R/soak_vj.py $C 2>&1 | grep -E "^shape|interleaved|guards|SOAK|FAIL|Error" | cut -c1-200
        python3 $R/lab/soak_change.py $C 150 2>&1 | grep -E "^shape|guards|SOAK|FAIL|Error" | cut -c1-200 ;;
  gsan) for tool in memcheck synccheck; do   # each sanitizer call capped at 900 s (0455's whole-kernel_fn memcheck hung)
        echo "== glue $tool"; timeout 900 compute-sanitizer --tool $tool --print-limit 10 python3 $G/lab/san_gld_glue.py $C 2>&1 | grep -E "ERROR SUMMARY|error detected|SAN|Error" | sort | uniq -c | head -10; echo "rc=${PIPESTATUS[0]}"
      done
      if [ "${GSAN_MOE:-0}" = 1 ]; then for tool in memcheck synccheck; do
        echo "== moe $tool"; timeout 900 compute-sanitizer --tool $tool --print-limit 10 --kernel-name regex=moe_fused python3 $R/san_vj.py $C moe 32,64,128,256 2>&1 | grep -E "ERROR SUMMARY|error detected|moe M=|Error" | sort | uniq -c | head -8
      done; fi ;;
  san) for tool in memcheck synccheck racecheck; do
        echo "== $tool"; compute-sanitizer --tool $tool --print-limit 10 --kernel-name regex=cutlass python3 $G/lab/san_glt.py $C 2>&1 | grep -E "ERROR SUMMARY|error detected|SAN|Error" | sort | uniq -c | head -8
      done ;;
esac
echo "GLT JOB $2 DONE"
