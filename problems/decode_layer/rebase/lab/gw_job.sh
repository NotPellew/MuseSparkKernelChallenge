#!/usr/bin/env bash
# glue-kernel num_warps sweep on np2c (lab/v_gw.py), nsys spans, same session. Combos ROUTE,B1,B2.
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys)
tags=()
for c in 8,16,16 1,16,16 2,16,16 4,16,16 8,8,8 8,32,32 4,8,8 8,16,16; do
  IFS=, read r b1 b2 <<< "$c"; tag=gw_${r}_${b1}_${b2}; [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && tag=${tag}b
  NP_GW_ROUTE=$r NP_GW_B1=$b1 NP_GW_B2=$b2 $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=stop --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $R/lab/v_gw.py $OUT/${tag}_nsys nsys 20 > $OUT/${tag}_nsys.log 2>&1
  echo "$tag rc=$? $(grep -E 'OUTPUT CHECK|ok=False' $OUT/${tag}_nsys.log | head -2)"
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
  tags+=($tag)
done
python3 $R/lab/ablate_compare.py $OUT "${tags[@]}" 2>&1 | tail -20
echo GW DONE
