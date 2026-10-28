#!/usr/bin/env bash
# Roofline inputs: bandwidth curve, routing / bytes / FLOPs per shape, and the routing ablation with persistent
# buffers (abl2p) next to a same-session baseline (abl0p) and boundary1+2 (abl5p).
set -uo pipefail
R=problems/decode_layer/rebase
OUT=$R/lab/results/fusion; mkdir -p $OUT
python3 $R/lab/bw_probe.py 2>&1 | grep -vE "^USDT|Warning"
python3 $R/lab/route_stats.py 2>&1 | grep -E "^ ?[0-9]+ T=|DONE|Error|error"
NSYS=$(command -v nsys)
for a in 0 2 5; do
  tag=abl${a}p
  NP_ABL=$a $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $R/lab/v_abl.py $OUT/${tag}_nsys nsys 20 \
    > $OUT/${tag}_nsys.log 2>&1
  echo "NP_ABL=$a ($tag) rc=$? $(grep -E 'OUTPUT CHECK' $OUT/${tag}_nsys.log)"
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
done
echo ROOFLINE JOBS DONE
