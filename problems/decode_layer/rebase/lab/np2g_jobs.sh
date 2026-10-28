#!/usr/bin/env bash
# np2g (R2M: routing in the MoE prologue) validation, most important first.
# usage: bash problems/decode_layer/rebase/lab/np2g_jobs.sh check|spans|soak|ab|san <tool>
set -uo pipefail
R=problems/decode_layer/rebase; C=$R/cand_vj_np2g.py; B=$R/cand_vj_np2c.py; OUT=$R/lab/results/fusion
case $1 in
  check) python3 $R/gate_vj.py $C 2>&1 | grep -E "np2g\]|guards|GATE|FAIL|BAD|Error|error" | tail -20 ;;
  spans) NSYS=$(command -v nsys); tags=()
         for v in c g; do f=$B; [ $v = g ] && f=$C
           tag=r2m_$v; [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && tag=${tag}b
           $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
             --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $f $OUT/${tag}_nsys nsys 20 > $OUT/${tag}_nsys.log 2>&1
           echo "$tag rc=$? $(grep -E 'OUTPUT CHECK|ok=False|np2g\]' $OUT/${tag}_nsys.log | head -4)"
           $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
           tags+=($tag)
         done
         python3 $R/lab/ablate_compare.py $OUT "${tags[@]}" 2>&1 | tail -16
         for t in "${tags[@]}"; do echo "== $t"; python3 $R/lab/fusion_analyze.py $OUT $t 2>&1 | grep -A10 -E "^### (decode|verify) (1|16|32) sliding" | grep -E "^###|\| (4|5|6|7) \|"; done ;;
  soak) SOAK_REPS=300 python3 $R/soak_vj.py $C 2>&1 | grep -E "^shape|interleaved|guards|SOAK|FAIL|Error|np2g\]" | cut -c1-200
        python3 $R/lab/soak_change.py $C 150 2>&1 | grep -E "^shape|guards|SOAK|FAIL|Error" | cut -c1-200 ;;
  ab) bash $R/lab/batch3_ab.sh r2m $C
      python3 $R/lab/merge_ab.py $R/lab/out_r2m_cand_vj_np2g $R/lab/out_r2m_aa > $R/lab/results/ab_r2m_np2g.json
      python3 dev/tools/abstat.py $R/lab/results/ab_r2m_np2g.json 2>&1 | grep -E "^blocks|VERDICT"
      (cd $R/lab && python3 pershape_aa.py out_r2m_cand_vj_np2g out_r2m_aa 2>&1 | tail -13) ;;
  san) tool=$2; k=moe_fused; [ "$tool" != racecheck ] && k='moe_fused|sk2_kernel'
       compute-sanitizer --tool $tool --print-limit 10 --kernel-name regex="$k" python3 $R/lab/san_r2m.py $C 2>&1 \
         | grep -E "ERROR SUMMARY|RACECHECK SUMMARY|error detected|hazard|SAN R2M|np2g\]" | sort | uniq -c | head -12 ;;
esac
echo "NP2G JOB $1 DONE"
