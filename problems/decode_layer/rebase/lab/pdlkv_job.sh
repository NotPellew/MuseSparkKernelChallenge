#!/usr/bin/env bash
# Attention prologue under PDL (lab/make_pdlkv.py): v_pdlkv (ATTN7 -DOKC_PDLKV=1), v_pdlkvq (+ qkv sk2 entry trigger).
#   check: gate (gate_vj.py) of both arms, then nsys spans np2c / v_pdlkv / v_pdlkvq (same session) + attention incr
#   ab:    6-block A/B of both arms vs np2c with one A/A, merge_ab + abstat + per-shape vs A/A
# usage: bash problems/decode_layer/rebase/lab/pdlkv_job.sh check|ab
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys)
case $1 in
  check)
    for v in pdlkv pdlkvq; do echo "== gate $v"
      python3 $R/gate_vj.py $R/lab/v_$v.py 2>&1 | grep -E "guards|GATE|FAIL|BAD|Error" | tail -6
    done
    tags=()
    for v in c kv kvq; do
      f=$R/cand_vj_np2c.py; [ $v = kv ] && f=$R/lab/v_pdlkv.py; [ $v = kvq ] && f=$R/lab/v_pdlkvq.py
      tag=kv_$v; [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && tag=${tag}b
      $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
        --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $f $OUT/${tag}_nsys nsys 20 > $OUT/${tag}_nsys.log 2>&1
      echo "$tag rc=$? $(grep -E 'OUTPUT CHECK|ok=False' $OUT/${tag}_nsys.log | head -2)"
      $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
      tags+=($tag)
    done
    python3 $R/lab/ablate_compare.py $OUT "${tags[@]}" 2>&1 | tail -16
    for t in "${tags[@]}"; do echo "== $t"; python3 $R/lab/fusion_analyze.py $OUT $t 2>&1 | grep -A4 -E "^### (decode|verify) (1|16|32) " | grep -E "^###|\| (0|1|2) \|"; done ;;
  ab)
    bash $R/lab/batch3_ab.sh kv $R/lab/v_pdlkv.py $R/lab/v_pdlkvq.py
    for n in v_pdlkv v_pdlkvq; do
      python3 $R/lab/merge_ab.py $R/lab/out_kv_$n $R/lab/out_kv_aa > $R/lab/results/ab_kv_$n.json
      echo "== $n"; python3 dev/tools/abstat.py $R/lab/results/ab_kv_$n.json 2>&1 | grep -E "^blocks|VERDICT"
      (cd $R/lab && python3 pershape_aa.py out_kv_$n out_kv_aa 2>&1 | tail -13)
    done ;;
esac
echo "PDLKV JOB $1 DONE"
