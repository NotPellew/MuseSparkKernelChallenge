#!/usr/bin/env bash
# Deeper phase-B ring in the small MoE builds (lab/make_ns.py): nsys spans (same session) of np2w, v_ns4, v_ns5,
# output check, span deltas and the MoE incr per shape.
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys)
tags=()
for v in w ns4 ns5; do
  f=$R/lab/v_$v.py; [ $v = w ] && f=$R/cand_vj_np2w.py
  tag=ns_$v; [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && tag=${tag}b
  $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $f $OUT/${tag}_nsys nsys 20 > $OUT/${tag}_nsys.log 2>&1
  echo "$tag rc=$? $(grep -E 'OUTPUT CHECK' $OUT/${tag}_nsys.log | head -1) bad shapes: $(grep -c 'ok=False' $OUT/${tag}_nsys.log)"
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
  tags+=($tag)
done
python3 $R/lab/ablate_compare.py $OUT "${tags[@]}" 2>&1 | tail -16
for t in "${tags[@]}"; do
  echo "== $t moe incr: $(python3 $R/lab/fusion_analyze.py $OUT $t 2>&1 | awk '/^### /{s=$2" "$3" "$4} /\| moe /{split($0, a, "|"); printf "%s:%s / ", s, a[7]}')"
done
echo "NS JOB DONE"
