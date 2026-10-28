#!/usr/bin/env bash
# OP3 sweep (lab/make_qk.py -> v_qk.py): nsys spans (same session) of np2c's qkv picks and each sweep config
# (NP_QK=<name> for every tokr), output check per run, then the span deltas and the qkv incr per T <= 32 shape.
# usage: bash problems/decode_layer/rebase/lab/qk_job.sh [config ...]
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys); V=$R/lab/v_qk.py
cfgs=("$@"); [ ${#cfgs[@]} -eq 0 ] && cfgs=(qkS_c2_r100 qkS_u1c2_r100 qkS_u1c2_r72 qkS_u1c3_r44 qkS_w8_r176 qkS_w8c2_r100)
tags=()
for c in base "${cfgs[@]}"; do
  tag=qk_$c; [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && tag=${tag}b
  if [ $c = base ]; then env -u NP_QK true; e=""; else e="NP_QK=$c"; fi
  env $e $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $V $OUT/${tag}_nsys nsys 20 > $OUT/${tag}_nsys.log 2>&1
  echo "$tag rc=$? $(grep -E 'OUTPUT CHECK' $OUT/${tag}_nsys.log | head -1) bad shapes: $(grep -c 'ok=False' $OUT/${tag}_nsys.log)"
  grep -E "Error|error" $OUT/${tag}_nsys.log | head -3
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
  tags+=($tag)
done
python3 $R/lab/ablate_compare.py $OUT "${tags[@]}" 2>&1 | tail -16
for t in "${tags[@]}"; do
  echo "== $t qkv incr: $(python3 $R/lab/fusion_analyze.py $OUT $t 2>&1 | awk '/^### /{s=$2" "$3" "$4} /\| 0 \| qkv /{split($0, a, "|"); printf "%s %s / ", s, a[7]}')"
done
echo "QK JOB DONE"
