#!/usr/bin/env bash
# L2-prefetch experiment: lab/v_pf.py under nsys, NP_PF = 0 (np2b path), 1 (o weights during attention),
# 2 (pooler head during boundary1), 3 (both), 0 again; same session, 20 cold-L2 replays per scored shape.
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys)
rm -f $OUT/pf*_nsys*; for a in 0 1 2 3 0; do
  tag=pf$a; [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && [ "$tag" = "pf0" ] && tag=pf0b
  NP_PF=$a $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $R/lab/v_pf.py $OUT/${tag}_nsys nsys 20 \
    > $OUT/${tag}_nsys.log 2>&1
  echo "NP_PF=$a ($tag) rc=$? $(grep -E 'OUTPUT CHECK|ok=False' $OUT/${tag}_nsys.log | head -2)"; grep -E "^[A-Za-z]*Error" $OUT/${tag}_nsys.log | tail -2
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
done
python3 $R/lab/ablate_compare.py $OUT pf0 pf1 pf2 pf3 pf0b 2>&1 | tail -18
echo PF DONE
