#!/usr/bin/env bash
# Local correctness gate for the Lead 2 dispatch copy. The caller holds the GPU
# lock (dev/gpurun). sm_120 cannot run v18 wgmma, and the skip returns before
# _hyb_load, so this gate checks the r12 fallback against the reference. The
# m32w dispatch itself is checked on the H200 by judge_replica --check ends.
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
export OKC_HYB_SKIP=1
export CUDA_HOME=/usr/local/cuda-13.4
export PATH=/usr/local/cuda-13.4/bin:$PATH
PY=.venv-judge/bin/python
C=${1:-dev/bf16_m32w/cand_m32w.py}
mkdir -p dev/bf16_m32w/logs
rc=0
run() {
  local name=$1
  shift
  echo "=== $name $(date -u +%T)"
  "$@" > "dev/bf16_m32w/logs/${name}.log" 2>&1
  local one=$?
  echo "=== $name exit $one $(date -u +%T)"
  tail -5 "dev/bf16_m32w/logs/${name}.log"
  if [[ $one -ne 0 ]]; then rc=1; fi
  return 0
}
run gate "$PY" dev/r5/gate_r5.py "$C" --mock
run replay "$PY" dev/r11/replay_r11.py "$C" --mock --force-frozen --reps 2 --scored-reps 3
run stress "$PY" dev/r13_hybrid/stress_local.py "$C"
run fastmath "$PY" dev/r13_hybrid/fastmath_probe.py
echo "ALLDONE rc=$rc"
exit "$rc"
