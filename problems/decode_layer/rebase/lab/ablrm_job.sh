#!/usr/bin/env bash
# kernel-REMOVAL ablation (glue kernel not launched in the timed graph; outputs in persistent buffers filled by a
# normal graph first): NP_ABL_RM = 0 (baseline), 1 boundary1, 2 routing, 4 boundary2, 7 all three
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys)
for a in 0 1 2 4 7; do
  tag=rm${a}
  NP_ABL_RM=$a $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $R/lab/v_abl.py $OUT/${tag}_nsys nsys 20 \
    > $OUT/${tag}_nsys.log 2>&1
  echo "NP_ABL_RM=$a ($tag) rc=$? $(grep -E 'OUTPUT CHECK' $OUT/${tag}_nsys.log)"; grep -iE "^[A-Za-z]*Error" $OUT/${tag}_nsys.log | tail -2
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
done
echo ABLRM DONE
