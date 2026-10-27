#!/usr/bin/env bash
# compute-sanitizer over tests/sanitizer_driver.py on the local card (sm_120: the wgmma / setmaxnreg kernels run as the
# mma.sync emulation build; the real sm_90a path is NOT covered, see README "what is unmeasured").
#   dev/gpurun tests/run_sanitizer.sh <memcheck|synccheck|racecheck|racecheck-syncload|racecheck-control>
# racecheck-syncload rebuilds with -DWV9_SYNC_LOAD (synchronous 16-B copies + plain mbarrier arrive: racecheck cannot follow
# cp.async.mbarrier.arrive across threads, so the cp.async ring is checked in that variant) -- exactly the reviews' two builds.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
PY=${PY:-../../../../.venv-judge/bin/python}
SAN=$CUDA_HOME/bin/compute-sanitizer
case "${1:?tool}" in
  memcheck)  exec $SAN --tool memcheck  --error-exitcode 9 "$PY" sanitizer_driver.py ;;
  synccheck) exec $SAN --tool synccheck --error-exitcode 9 "$PY" sanitizer_driver.py ;;
  racecheck) exec $SAN --tool racecheck --racecheck-memcpy-async no --error-exitcode 9 "$PY" sanitizer_driver.py ;;
  racecheck-control)  # positive control: async-copy tracking ON on one TU case; the known cp.async.mbarrier class must be reported
    exec $SAN --tool racecheck --racecheck-memcpy-async yes "$PY" sanitizer_driver.py "batch 5, ctx 100, heads tp8, layer full, page 1, q_len 8, dist soft" ;;
  racecheck-syncload) MUSE_ATTN_NVCC_FLAGS="-DWV9_SYNC_LOAD" exec $SAN --tool racecheck --error-exitcode 9 "$PY" sanitizer_driver.py ;;
esac
