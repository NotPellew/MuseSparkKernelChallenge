#!/usr/bin/env bash
# nsys spans of np2b + several candidates in ONE session (base first and last, to see drift), then the span table and
# the per-stage incr table of each.  usage: bash problems/decode_layer/gemm_largeT/spans_multi.sh <tag> <cand.py>...
set -uo pipefail
R=problems/decode_layer/rebase; F=$R/lab/results/fusion; NSYS=$(command -v nsys); TAG=$1; shift
B=$R/cand_vj_np2b.py; tags=()
i=0
for V in $B "$@" $B; do
  i=$((i+1)); n=$(basename $V .py); tag=gm_${TAG}_${i}_$n
  $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $F/${tag}_nsys python3 $R/lab/fusion_driver.py $V $F/${tag}_nsys nsys 20 > $F/${tag}_nsys.log 2>&1
  echo "$tag rc=$? $(grep -E 'OUTPUT CHECK' $F/${tag}_nsys.log | head -1) bad: $(grep -c 'ok=False' $F/${tag}_nsys.log)"
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $F/${tag}_nsys $F/${tag}_nsys.nsys-rep > /dev/null 2>&1
  rm -f $F/${tag}_nsys.sqlite
  tags+=($tag)
done
python3 $R/lab/ablate_compare.py $F "${tags[@]}" 2>&1 | tail -20
for t in "${tags[@]}"; do echo "== $t"; python3 $R/lab/fusion_analyze.py $F $t 2>&1 | grep -A15 "^| shape | span" | grep -E "verify (16|32)" | head -4; done
echo "SPANS MULTI DONE"
