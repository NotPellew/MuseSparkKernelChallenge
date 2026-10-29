#!/usr/bin/env bash
# KernelLab L2 (GROKBOT_answer_2026-10-29zo): nsys-only kernel timeline of stack8d (no new kernel code), CUDA-graph
# replays as the judge times them (h200/nsys.sh: --cuda-graph-trace=node, 512 MB L2 flush between replays, 10 replays),
# sliding layers at T = 128 / 256 (the L2 gap rule) and T = 1 / 8 / 16 (sk2 durations for the ncu cross-check).
#   bash problems/decode_layer/stack/ncu_proj/run_nsys.sh
# Outputs h200/results/s8d_nsys/: s8d_<T>.nsys-rep / _cuda_gpu_trace.csv per shape, summary.txt (nsys_sum.py: timeline,
# L2 lines + L2_DECISION), sk2_durations.csv (read by run_ncu.sh's ncu_sum.py --nsys).
# Exit 1 on md5 mismatch, a failed shape (no report / Traceback), or NSYS_SUM FAILED; 3 if nsys is missing.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=problems/decode_layer/stack/ncu_proj
C=problems/decode_layer/stack/cand_stack8d.py
OUT=h200/results/s8d_nsys
mkdir -p $OUT
echo "RUN_NSYS start $(date -u +%FT%TZ)"
(cd $D && md5sum -c --quiet MD5SUMS) || { echo "MD5 MISMATCH vs ncu_proj/MD5SUMS"; exit 1; }
echo "cand $(md5sum $C)" | tee $OUT/stamp.txt
FAIL=0
run() {   # run <tag> <shape>
  echo "== $1 $(date -u +%T) | $2"
  timeout 300 bash h200/nsys.sh --cand $C --problem muse_decode_layer --shape "$2" --iters 10 --mode graph \
    --out $OUT --name s8d_$1 > $OUT/run_$1.log 2>&1; local rc=$?
  [ $rc = 3 ] && { echo "nsys missing"; exit 3; }
  if [ $rc != 0 ] || grep -q "Traceback" $OUT/s8d_$1.nsys.log $OUT/run_$1.log || [ ! -f $OUT/s8d_$1_cuda_gpu_trace.csv ]; then
    echo "SHAPE $1 FAILED rc=$rc"; tail -5 $OUT/run_$1.log; FAIL=1
  fi
  grep -E "^\[o1\]|^\[path\]" $OUT/s8d_$1.nsys.log | head -2 | cut -c1-200
}
run T128 "batch 16, ctx 80000, layer sliding, page 1, q_len 8, spread agentic, dist soft"
run T256 "batch 32, ctx 80000, layer sliding, page 1, q_len 8, spread agentic, dist soft"
run T1 "batch 1, ctx 80000, layer sliding, page 1, dist soft"
run T8 "batch 1, ctx 80000, layer sliding, page 1, q_len 8, dist soft"
run T16 "batch 16, ctx 80000, layer sliding, page 1, spread agentic, dist soft"
python3 $D/nsys_sum.py $OUT T128 T256 T1 T8 T16 > $OUT/summary.txt 2>&1 || FAIL=1
grep -vE "^[0-9]+ \|" $OUT/summary.txt
grep -q "^NSYS_SUM OK" $OUT/summary.txt || { echo "NSYS_SUM not OK"; FAIL=1; }
echo "RUN_NSYS DONE $(date -u +%FT%TZ) fail=$FAIL"
exit $FAIL
