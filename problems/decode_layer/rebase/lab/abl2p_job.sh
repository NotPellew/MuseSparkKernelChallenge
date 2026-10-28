#!/usr/bin/env bash
# routing ablation with persistent buffers (abl2p) + same-session baseline (abl0q)
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys)
for a in 0 2; do
  tag=abl${a}q
  NP_ABL=$a $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $R/lab/v_abl.py $OUT/${tag}_nsys nsys 20 \
    > $OUT/${tag}_nsys.log 2>&1
  echo "NP_ABL=$a ($tag) rc=$? $(grep -E 'OUTPUT CHECK' $OUT/${tag}_nsys.log)"; tail -3 $OUT/${tag}_nsys.log | grep -i error
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
done
echo ABL2P DONE
