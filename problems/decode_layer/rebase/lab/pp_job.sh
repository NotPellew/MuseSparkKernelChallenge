#!/usr/bin/env bash
# Prefetch piggyback (lab/make_pp.py): extra prefetch-only CTAs in the attention launch at the 1-D sliding shapes.
#   spans: nsys spans (same session) of np2c and the three arms (e: empty extra CTAs, o: o's weights, op: o + 16 MB
#          of the pooler stream), with the [pp] extra-CTA log and the output check; then per-shape span deltas.
#   ab:    6-block A/B of the three arms vs np2c with one A/A (batch3_ab.sh), then merge_ab + abstat per arm.
# usage: bash problems/decode_layer/rebase/lab/pp_job.sh spans|ab
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys)
case $1 in
  spans)
    tags=()
    for v in c e o op; do
      f=$R/lab/v_pp_$v.py; [ $v = c ] && f=$R/cand_vj_np2c.py
      tag=pp_$v; [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && tag=${tag}b
      NP_PP_LOG=1 $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
        --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $f $OUT/${tag}_nsys nsys 20 > $OUT/${tag}_nsys.log 2>&1
      echo "$tag rc=$? $(grep -E 'OUTPUT CHECK|ok=False' $OUT/${tag}_nsys.log | head -2)"
      grep -E "^\[pp\]" $OUT/${tag}_nsys.log | sort -u
      $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
      tags+=($tag)
    done
    python3 $R/lab/ablate_compare.py $OUT "${tags[@]}" 2>&1 | tail -24
    for t in "${tags[@]}"; do echo "== $t"; python3 $R/lab/fusion_analyze.py $OUT $t 2>&1 | grep -A12 -E "^### (decode 1 sliding|verify 1 sliding)" | grep -E "^###|\| (0|1|2|3|4|5) \|"; done ;;
  ab)
    bash $R/lab/batch3_ab.sh pp $R/lab/v_pp_o.py $R/lab/v_pp_op.py $R/lab/v_pp_e.py
    for n in v_pp_o v_pp_op v_pp_e; do
      python3 $R/lab/merge_ab.py $R/lab/out_pp_$n $R/lab/out_pp_aa > $R/lab/results/ab_pp_$n.json
      echo "== $n"; python3 dev/tools/abstat.py $R/lab/results/ab_pp_$n.json 2>&1 | tail -22
    done ;;
esac
echo "PP JOB $1 DONE"
