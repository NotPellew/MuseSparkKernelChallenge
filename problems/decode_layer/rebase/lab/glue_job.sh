#!/usr/bin/env bash
# Glue kernels (lab/make_glue.py -> v_glue.py, base np2b): nsys spans (same session) for NP_GLUE = "" (np2b), b1, rt,
# b2, all; output check per run; span deltas and the glue kernels' incr per shape.
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys); V=$R/lab/v_glue.py
tags=()
for c in none b1 rt b2 b1,rt,b2; do
  tag=gl_$(echo $c | tr ',' '_'); [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && tag=${tag}b
  e=$c; [ $c = none ] && e=""
  NP_GLUE=$e $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $V $OUT/${tag}_nsys nsys 20 > $OUT/${tag}_nsys.log 2>&1
  echo "$tag rc=$? $(grep -E 'OUTPUT CHECK' $OUT/${tag}_nsys.log | head -1) bad shapes: $(grep -c 'ok=False' $OUT/${tag}_nsys.log)"
  grep -E "Traceback|Error" $OUT/${tag}_nsys.log | head -3
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
  tags+=($tag)
done
python3 $R/lab/ablate_compare.py $OUT "${tags[@]}" 2>&1 | tail -18
for t in "${tags[@]}"; do
  echo "== $t glue incr: $(python3 $R/lab/fusion_analyze.py $OUT $t 2>&1 | awk '/^### /{s=$2" "$3" "$4} /\| (bnd1|route|bnd2) /{split($0, a, "|"); printf "%s %s %s:%s / ", s, a[3], a[4], a[7]}')"
done
echo "GLUE JOB DONE"
