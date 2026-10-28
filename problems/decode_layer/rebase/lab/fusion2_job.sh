#!/usr/bin/env bash
# F2 v2 (warp-segmented epilogue) and F1: correctness + gate for np2d and np2f, then same-session nsys spans
# np2c / np2d / np2f / np2c. usage (repo root): bash problems/decode_layer/rebase/lab/fusion2_job.sh
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys)
python3 $R/lab/san_f2.py $R/cand_vj_np2d.py 2>&1 | grep -E "BAD|SAN F2|Error" | tail -3
python3 $R/lab/san_f1.py $R/cand_vj_np2f.py 2>&1 | grep -E "BAD|SAN F1|Error" | tail -3
for c in np2d np2f; do python3 $R/gate_vj.py $R/cand_vj_$c.py 2>&1 | grep -E "np2f\]|np2d\]|GATE|FAIL|BAD|Error" | sed "s/^/$c: /"; done
for v in np2c np2d np2f np2cb; do f=$R/cand_vj_${v%b}.py
  $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/g2_${v}_nsys python3 $R/lab/fusion_driver.py $f $OUT/g2_${v}_nsys nsys 20 > $OUT/g2_${v}_nsys.log 2>&1
  echo "$v rc=$? $(grep -E 'OUTPUT CHECK|ok=False' $OUT/g2_${v}_nsys.log | head -2)"
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/g2_${v}_nsys $OUT/g2_${v}_nsys.nsys-rep > /dev/null 2>&1
done
python3 $R/lab/ablate_compare.py $OUT g2_np2c g2_np2d g2_np2f g2_np2cb 2>&1 | tail -18
echo FUSION2 DONE
