#!/usr/bin/env bash
# T >= 128 glue (lab/v_gluelt.py): bit-exact check, then nsys spans in one session for
# NP_GLUELT = base, t2, t4, b1=occ. Output check (fusion_driver, vs the reference) on every arm.
# Run from the repo root, inside the judge image on the H200.
set -uo pipefail
R=problems/decode_layer/rebase
OUT=$R/lab/results/fusion
NSYS=$(command -v nsys)
V=$R/lab/v_gluelt.py
mkdir -p "$OUT"
python3 $R/lab/gluelt_check.py > $OUT/glt_check.log 2>&1
echo "check rc=$? $(tail -1 $OUT/glt_check.log)"
grep -E "FAIL|equal=False|Error|Traceback" $OUT/glt_check.log | head -20
tail -1 $OUT/glt_check.log | grep -q "GLUELT CHECK OK" || { echo "GLUELT CHECK FAILED"; exit 1; }
tags=()
for c in base t2 t4 occ; do
  tag=glt_$c
  [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && tag=${tag}b
  e=$c
  [ "$c" = base ] && e=""
  [ "$c" = occ ] && e="b1=occ"
  NP_GLUELT=$e $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o $OUT/${tag}_nsys python3 $R/lab/fusion_driver.py $V $OUT/${tag}_nsys nsys 20 \
    > $OUT/${tag}_nsys.log 2>&1
  echo "$tag rc=$? $(grep -E 'OUTPUT CHECK' $OUT/${tag}_nsys.log | head -1) bad shapes: $(grep -c 'ok=False' $OUT/${tag}_nsys.log)"
  grep -E "Traceback|Error" $OUT/${tag}_nsys.log | head -3
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
  tags+=("$tag")
done
python3 $R/lab/ablate_compare.py $OUT "${tags[@]}" | tee $OUT/glt_spans.txt
for t in "${tags[@]}"; do
  echo "== $t"
  python3 $R/lab/fusion_analyze.py $OUT "$t" 2>/dev/null | awk '/^### /{s=$2" "$3" "$4} /\| (verify|decode) /{print}'
done
echo "GLUELT JOB DONE"
