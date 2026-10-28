#!/usr/bin/env bash
# Phase-0 ablation timing: lab/v_abl.py under nsys with NP_ABL = 0 (np2b's path), 1 (boundary1 work skipped),
# 2 (routing), 4 (boundary2), 7 (all three); 20 cold-L2 replays per scored shape each, same session.
# usage (repo root, dev box): bash problems/decode_layer/rebase/lab/ablate_profile.sh
set -uo pipefail
R=problems/decode_layer/rebase
OUT=$R/lab/results/fusion; mkdir -p $OUT
NSYS=$(command -v nsys)
for a in 0 1 2 4 7 0; do
  tag=abl$a; [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && tag=abl${a}b
  NP_ABL=$a $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $R/lab/v_abl.py $OUT/${tag}_nsys nsys 20 \
    > $OUT/${tag}_nsys.log 2>&1
  echo "NP_ABL=$a ($tag) rc=$? $(grep -E 'OUTPUT CHECK' $OUT/${tag}_nsys.log)"
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
done
echo ABLATE DONE
