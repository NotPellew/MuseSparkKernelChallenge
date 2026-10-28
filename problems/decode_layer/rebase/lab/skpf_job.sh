#!/usr/bin/env bash
# PDL-window weight traffic: np2c vs BFP_PDL_N 4 / 16 vs sk2 L2 self-prefetch 8 / 32 stages; nsys spans, same session
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys)
for v in np2c pdln4 pdln16 skpf8 skpf32 np2cb; do
  f=$R/lab/v_$v.py; [ "$v" = np2c ] || [ "$v" = np2cb ] && f=$R/cand_vj_np2c.py
  $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/sk_${v}_nsys python3 $R/lab/fusion_driver.py $f $OUT/sk_${v}_nsys nsys 20 > $OUT/sk_${v}_nsys.log 2>&1
  echo "$v rc=$? $(grep -E 'OUTPUT CHECK|ok=False' $OUT/sk_${v}_nsys.log | head -2)"
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/sk_${v}_nsys $OUT/sk_${v}_nsys.nsys-rep > /dev/null 2>&1
done
python3 $R/lab/ablate_compare.py $OUT sk_np2c sk_pdln4 sk_pdln16 sk_skpf8 sk_skpf32 sk_np2cb 2>&1 | tail -18
echo SKPF DONE
