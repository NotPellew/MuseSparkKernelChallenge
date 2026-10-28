#!/usr/bin/env bash
# np2rr (_route_split removed at T <= 16: routing + norm in the fused pooler + router kernel) validation.
# usage: bash problems/decode_layer/rebase/lab/np2rr_jobs.sh spans|check|ab
set -uo pipefail
R=problems/decode_layer/rebase; C=$R/cand_vj_np2rr.py; B=$R/cand_vj_np2w.py; OUT=$R/lab/results/fusion
case $1 in
  spans) NSYS=$(command -v nsys); tags=()
         arms=("${@:2}"); [ ${#arms[@]} -eq 0 ] && arms=(rr)   # extra candidate tags: rr = cand_vj_np2rr.py, rr2a, ...
         for v in w "${arms[@]}"; do f=$B; [ $v != w ] && f=$R/cand_vj_np2$v.py
           tag=rr_$v; [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && tag=${tag}b
           $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
             --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $f $OUT/${tag}_nsys nsys 20 > $OUT/${tag}_nsys.log 2>&1
           echo "$tag rc=$? $(grep -E 'OUTPUT CHECK' $OUT/${tag}_nsys.log | head -1) bad shapes: $(grep -c 'ok=False' $OUT/${tag}_nsys.log) $(grep -E 'np2rr\]' $OUT/${tag}_nsys.log | head -2)"
           $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
           tags+=($tag)
         done
         python3 $R/lab/ablate_compare.py $OUT "${tags[@]}" 2>&1 | tail -16
         for t in "${tags[@]}"; do echo "== $t"; python3 $R/lab/fusion_analyze.py $OUT $t 2>&1 | grep -A11 -E "^### (decode|verify) (1|16) " | grep -E "^###|\| (4|5|6|7) \|"; done ;;
  check) python3 $R/gate_vj.py $C 2>&1 | grep -E "np2rr\]|guards|GATE|FAIL|BAD|Error|error" | tail -8
         SOAK_REPS=300 python3 $R/soak_vj.py $C 2>&1 | grep -E "interleaved|guards|SOAK|FAIL|Error" | cut -c1-200 | tail -6
         python3 $R/lab/soak_change.py $C 150 2>&1 | grep -E "guards|SOAK|FAIL|Error" | cut -c1-200 | tail -6 ;;
  ab) NB=10 bash $R/lab/ab_base.sh $B $R/lab/v_aa_np2w.py rr $C ;;
esac
echo "NP2RR JOB $1 DONE"
