#!/usr/bin/env bash
# Window B core arm F1 (Yannic Q6 "why did the boundary fold lose", KernelLab 30zi): per-kernel nsys spans of np2c (base),
# np2d (F2 v2, 6fd09bea), np2f (F1+F2, 4ddaab89) and np2cb (base again = the run-to-run noise), all 12 scored shapes,
# 20 graph replays each, the same driver / method as np2d_jobs.sh spans (fusion_driver.py: flush between replays).
#   bash problems/decode_layer/rebase/lab/np2f_spans.sh          -> h200/results/f1_spans/ (+ ablate_compare table)
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion_f1; mkdir -p $OUT
declare -A F=( [np2c]=$R/cand_vj_np2c.py [np2d]=$R/cand_vj_np2d.py [np2f]=$R/cand_vj_np2f.py [np2cb]=$R/cand_vj_np2c.py )
md5sum ${F[np2c]} ${F[np2d]} ${F[np2f]}
[ "$(md5sum ${F[np2c]} | cut -c1-8)" = ef265935 ] && [ "$(md5sum ${F[np2d]} | cut -c1-8)" = 6fd09bea ] && [ "$(md5sum ${F[np2f]} | cut -c1-8)" = 4ddaab89 ] || { echo "np2c / np2d / np2f md5 mismatch"; exit 1; }
NSYS=$(command -v nsys); FAIL=0
for v in np2c np2d np2f np2cb; do
  $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/f2_${v}_nsys python3 $R/lab/fusion_driver.py ${F[$v]} $OUT/f2_${v}_nsys nsys 20 > $OUT/f2_${v}_nsys.log 2>&1
  r=$?; echo "$v rc=$r $(grep -E 'OUTPUT CHECK|ok=False' $OUT/f2_${v}_nsys.log | head -2)"; [ $r = 0 ] || FAIL=1
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/f2_${v}_nsys $OUT/f2_${v}_nsys.nsys-rep > /dev/null 2>&1
  rs=$?; [ $rs = 0 ] || { echo "$v nsys stats rc=$rs"; FAIL=1; }
done
python3 $R/lab/ablate_compare.py $OUT f2_np2c f2_np2d f2_np2f f2_np2cb 2>&1 | tail -24 | tee $OUT/compare.txt
mkdir -p h200/results/f1_spans && cp -a $OUT/. h200/results/f1_spans/
echo "F1 SPANS DONE fail=$FAIL"; exit $FAIL
