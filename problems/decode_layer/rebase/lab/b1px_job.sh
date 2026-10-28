#!/usr/bin/env bash
# LAB proxy: np2w vs _boundary1 removed at T <= 32 vs removed + pooler prologue chain.
# One session, all 12 shapes (the decision uses T <= 8). Outputs of the removed arms may be wrong.
# Run from the repo root inside the judge image.
set -uo pipefail
R=problems/decode_layer/rebase
OUT=$R/lab/results/fusion
NSYS=$(command -v nsys)
mkdir -p "$OUT"
tags=()
run() {
  local tag=$1 envv=$2 cand=$3
  [ -f $OUT/${tag}_nsys_cuda_gpu_trace.csv ] && tag=${tag}b
  env $envv $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=stop --force-overwrite true -o $OUT/${tag}_nsys \
    python3 $R/lab/fusion_driver.py $cand $OUT/${tag}_nsys nsys 20 \
    > $OUT/${tag}_nsys.log 2>&1
  echo "$tag rc=$? $(grep -E 'OUTPUT CHECK|b1px timeout' $OUT/${tag}_nsys.log | head -3) bad=$(grep -c 'ok=False' $OUT/${tag}_nsys.log || true)"
  grep -E "Traceback|b1px timeout" $OUT/${tag}_nsys.log | head -5
  $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${tag}_nsys $OUT/${tag}_nsys.nsys-rep > /dev/null 2>&1
  tags+=("$tag")
}
run b1px3_np2w '' $R/cand_vj_np2w.py
run b1px3_rm NP_ABL_RM=1 $R/lab/v_b1rm.py
run b1px3_px NP_ABL_RM=1 $R/lab/v_b1px.py
python3 $R/lab/ablate_compare.py $OUT "${tags[@]}" | tee $OUT/b1px3_spans.txt
for t in "${tags[@]}"; do
  echo "== $t"
  python3 $R/lab/fusion_analyze.py $OUT "$t" 2>/dev/null | awk '/^### /{s=$2" "$3" "$4} /\| (verify|decode) /{print}'
done
echo "B1PX JOB DONE"
