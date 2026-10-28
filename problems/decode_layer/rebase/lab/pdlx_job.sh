#!/usr/bin/env bash
# per-boundary PDL above T 32: lab/v_pdlx.py with NP_PDLX = 0 (np2c), 1 (glue), 3 (glue + MoE), 7 (+ split-K), 0 again
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys)
for a in 0 1 3 7 0; do
  tag=pdlx$a; [ "$a" = 0 ] && [ -f $OUT/pdlx0_nsys_cuda_gpu_trace.csv ] && tag=pdlx0b
  NP_PDLX=$a $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $R/lab/v_pdlx.py $OUT/${tag}_nsys nsys 20 > $OUT/${tag}_nsys.log 2>&1
  echo "NP_PDLX=$a ($tag) rc=$? $(grep -E 'OUTPUT CHECK|ok=False' $OUT/${tag}_nsys.log | head -2)"
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
done
python3 $R/lab/ablate_compare.py $OUT pdlx0 pdlx1 pdlx3 pdlx7 pdlx0b 2>&1 | tail -18
echo PDLX DONE
