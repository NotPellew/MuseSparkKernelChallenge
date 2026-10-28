#!/usr/bin/env bash
# OP3 stream-K timing proxy (lab/make_qksk.py -> v_qksk.py; outputs wrong by design): nsys spans with the qkv sk2 on
# 96 CTAs (NP_QKSK unset = np2c) vs NP_QKSK CTAs, qkv kernel name / grid / incr per T <= 32 shape.
set -uo pipefail
R=problems/decode_layer/rebase; OUT=$R/lab/results/fusion; NSYS=$(command -v nsys); V=$R/lab/v_qksk.py
for n in 0 132 "$@"; do
  tag=qksk_$n; [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && tag=${tag}b
  NP_QKSK=$n $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $V $OUT/${tag}_nsys nsys 20 > $OUT/${tag}_nsys.log 2>&1
  echo "$tag rc=$? (proxy runs are wrong by design) bad shapes: $(grep -c 'ok=False' $OUT/${tag}_nsys.log); $(grep -iE 'disabled' $OUT/${tag}_nsys.log | head -2)"
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
  echo "== $tag qkv (kernel grid dur incr): $(python3 $R/lab/fusion_analyze.py $OUT $tag 2>&1 | awk '/^### /{s=$2" "$3" "$4} /\| 0 \| qkv /{split($0, a, "|"); printf "%s:%s%s%s%s / ", s, a[5], a[6], a[7], a[8]}')"
done
echo "QKSK JOB DONE"
