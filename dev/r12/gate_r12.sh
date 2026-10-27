#!/usr/bin/env bash
# Local gate for an r12 candidate. Invoke under the shared GPU lock:
#   dev/gpurun bash dev/r12/gate_r12.sh <cand.py> [routing|lossless|all]
# routing: judge-like replays (scored m plus 96, 127, 129, 192, 255, 257, 300, every layer)
#          and the 9 judge tests with CUDA-graph replay.
# lossless: the compressed-path checks. Run this when a change touches lsk/lzk.
# Logs stay under dev/r12/. Does not call gpurun (the caller holds the lock).
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
PY=.venv-judge/bin/python
C=${1:?candidate path}
WHAT=${2:-routing}
TAG=$(basename "$C" .py)
mkdir -p dev/r12/logs
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
run() {
  local name=$1
  shift
  echo "=== $name $(date -u +%T)"
  "$@" > "dev/r12/logs/${name}_${TAG}.log" 2>&1
  local rc=$?
  echo "=== $name exit $rc $(date -u +%T)"
  tail -3 "dev/r12/logs/${name}_${TAG}.log"
  return "$rc"
}
rc=0
if [[ $WHAT == routing || $WHAT == all ]]; then
  run replay "$PY" dev/r11/replay_r11.py "$C" --mock --force-frozen || rc=1
  run gate "$PY" dev/r5/gate_r5.py "$C" --mock || rc=1
fi
if [[ $WHAT == lossless || $WHAT == all ]]; then
  run guard "$PY" dev/r10/guard_test.py "$C" || rc=1
  run exact_cz7 "$PY" dev/r10/rv/exact_cz7.py --seeds 5151,1234 --sweep-seeds 5151 || rc=1
  run exact_lzk "$PY" dev/r9/exact_check.py "$C" --seeds 5151,1234 --quick || rc=1
  run adv_lzk "$PY" dev/r9/adv_check.py "$C" || rc=1
  run adv_cz7 "$PY" dev/r10/rv/adv_cz7.py || rc=1
fi
echo "ALLDONE rc=$rc"
exit "$rc"
