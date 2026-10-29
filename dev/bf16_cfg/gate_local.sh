#!/usr/bin/env bash
# Local correctness gate. The caller holds the GPU lock (dev/gpurun).
# sm_120 cannot run the v18 wgmma cubins. OKC_HYB_SKIP keeps every route on
# cand_r12_a, so this gate does not execute the new router or m32w instances.
# Logs stay under dev/bf16_cfg/logs and do not touch dev/r13_hybrid/logs.
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
export OKC_HYB_SKIP=1
export CUDA_HOME=/usr/local/cuda-13.4
export PATH=/usr/local/cuda-13.4/bin:$PATH
PY=.venv-judge/bin/python
C=${1:?candidate}
NAME=$(basename "$C" .py)
mkdir -p "dev/bf16_cfg/logs/${NAME}"
rc=0
run() {
  local name=$1
  shift
  echo "=== $name $(date -u +%T)"
  "$@" > "dev/bf16_cfg/logs/${NAME}/${name}.log" 2>&1
  local one=$?
  echo "=== $name exit $one $(date -u +%T)"
  tail -5 "dev/bf16_cfg/logs/${NAME}/${name}.log"
  if [[ $one -ne 0 ]]; then rc=1; fi
  return 0
}
run gate "$PY" dev/r5/gate_r5.py "$C" --mock
run replay "$PY" dev/r11/replay_r11.py "$C" --mock --force-frozen --reps 2 --scored-reps 3
run stress "$PY" dev/r13_hybrid/stress_local.py "$C"
run fastmath "$PY" dev/r13_hybrid/fastmath_probe.py
echo "ALLDONE rc=$rc"
exit "$rc"
